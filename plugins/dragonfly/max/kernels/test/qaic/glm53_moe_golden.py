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
"""Inputs and golden for `moe.glm53.decode`: one device's share of a
GLM-5.3-Flash MoE layer at the TP8 shape (hidden 4096, 288 experts, top 8,
expert and shared-expert slices of 256 rows).

The packed weights are drawn directly as chunk grids (`qaic/mxfp4.mojo`,
`qaic/mxfp8.mojo`): random code bytes (E4M3's NaN codes excluded) behind
random E8M0 scale bytes, so every grid is valid by construction and the golden
decodes exactly what the device decodes. `_unpack` is the inverse of the
converter's packer (`_pack_chunk_grid`).

The golden follows the MoE layer in float64 and rounds to fp16 where the
graph and the kernel store fp16: the gate and up projections, the activation,
each expert's down projection, the routed sum, the shared expert and the final
sum. The router weights are fp16 of `score / sum(top scores) * 2.5`.
"""

from __future__ import annotations

import numpy as np

HIDDEN = 4096
EXPERTS = 288
TOP_K = 8
MOE_DIM = 256
SHARED_DIM = 256
SWIGLU_LIMIT = 10.0
ROUTED_SCALING = 2.5

_TILE = 32
_CHUNK_K = 128
_SCALES = 128
_E8M0_BIAS = 127
_ROUTER_STD = 0.031
# The checkpoint's e_score_correction_bias range (layer 3).
_BIAS_RANGE = (4.995, 14.515)
# Scale-byte ranges: large enough that some gates pass the clamp at 10.
_EXPERT_GU_SCALES = (119, 123)
_EXPERT_DOWN_SCALES = (118, 122)
_SHARED_GU_SCALES = (113, 117)
_SHARED_DOWN_SCALES = (112, 116)


def _e2m1_table() -> np.ndarray:
    codes = np.arange(16)
    e = (codes >> 1) & 3
    m = codes & 1
    mag = np.where(e == 0, m * 0.5, np.exp2(e - 1.0) * (1.0 + 0.5 * m))
    return np.where(codes & 8, -mag, mag)


def _e4m3_table() -> np.ndarray:
    codes = np.arange(256)
    e = (codes >> 3) & 15
    m = codes & 7
    mag = np.where(
        e == 0, m * np.exp2(-9.0), np.exp2(e - 7.0) * (1.0 + m / 8.0)
    )
    return np.where(codes & 128, -mag, mag)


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
    weight (per leading index)."""
    tiles, chunks = n // _TILE, k // _CHUNK_K
    shape = (*lead, tiles, chunks)
    values = rng.integers(0, 256, (*shape, _value_bytes(mxfp4)), dtype=np.uint8)
    if not mxfp4:
        nan = (values & 0x7F) == 0x7F
        values[nan] ^= 1
    scale = rng.integers(
        scales[0], scales[1] + 1, (*shape, _SCALES), dtype=np.uint8
    )
    grid = np.concatenate([scale, values], axis=-1)
    return np.ascontiguousarray(grid.reshape(*lead, tiles, -1))


def _unpack(grid: np.ndarray, n: int, k: int, mxfp4: bool) -> np.ndarray:
    """Decodes one `[tiles, chunks * chunk_bytes]` grid to `[n, k]` float64."""
    tiles, chunks = n // _TILE, k // _CHUNK_K
    g = grid.reshape(tiles, chunks, _SCALES + _value_bytes(mxfp4))
    # Scale byte s of a chunk covers row s % 32, K-group s // 32.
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
    # Value v of a chunk is (row, k) with v = 64 * (k // 2) + 2 * row + k % 2.
    codes = (
        codes.reshape(tiles, chunks, 64, _TILE, 2)
        .transpose(0, 3, 1, 2, 4)
        .reshape(n, k)
    )
    factor = np.exp2(scale.astype(np.float64) - _E8M0_BIAS)
    return table[codes.astype(np.int64)] * np.repeat(factor, 32, axis=1)


def make_case(
    tokens: int, seed: int, spread: bool = False
) -> dict[str, np.ndarray]:
    """The op's inputs for `tokens` rows; weights are shared by every row
    count with the same seed. With `spread` the correction bias is drawn
    over [0, 0.01] instead of the checkpoint's range, so the scores alone
    select and the rows' experts rarely coincide."""
    rng = np.random.default_rng(seed)
    weights = np.random.default_rng(seed + 1000)
    return {
        "x": rng.standard_normal((tokens, HIDDEN)).astype(np.float16),
        "gate_weight": (
            weights.standard_normal((EXPERTS, HIDDEN)) * _ROUTER_STD
        ).astype(np.float16),
        "bias": weights.uniform(
            *((0.0, 0.01) if spread else _BIAS_RANGE), EXPERTS
        ).astype(np.float32),
        "shared_gate": _random_grid(
            weights, (), SHARED_DIM, HIDDEN, False, _SHARED_GU_SCALES
        ),
        "shared_up": _random_grid(
            weights, (), SHARED_DIM, HIDDEN, False, _SHARED_GU_SCALES
        ),
        "shared_down": _random_grid(
            weights, (), HIDDEN, SHARED_DIM, False, _SHARED_DOWN_SCALES
        ),
        "experts_gate": _random_grid(
            weights, (EXPERTS,), MOE_DIM, HIDDEN, True, _EXPERT_GU_SCALES
        ),
        "experts_up": _random_grid(
            weights, (EXPERTS,), MOE_DIM, HIDDEN, True, _EXPERT_GU_SCALES
        ),
        "experts_down": _random_grid(
            weights, (EXPERTS,), HIDDEN, MOE_DIM, True, _EXPERT_DOWN_SCALES
        ),
    }


def _f16(x: np.ndarray) -> np.ndarray:
    return x.astype(np.float16).astype(np.float64)


def _swiglu(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    g, u = gate, up
    # 0: no clamp, the GLM 744B models' SwiGLU.
    if SWIGLU_LIMIT:
        g = np.minimum(gate, SWIGLU_LIMIT)
        u = np.clip(up, -SWIGLU_LIMIT, SWIGLU_LIMIT)
    return _f16(g / (1.0 + np.exp(-g)) * u)


def route(
    case: dict[str, np.ndarray], swap: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """`(top-k indices [T, k], fp16 weights [T, k] as float64)`, as
    `Glm53Router` computes them. With `swap` every row takes its (k+1)-th
    biased expert in place of its k-th: the selection a near tie flips to."""
    x = case["x"].astype(np.float64)
    logits = x @ case["gate_weight"].astype(np.float64).T
    scores = 1.0 / (1.0 + np.exp(-logits))
    biased = scores + case["bias"].astype(np.float64)
    idx = np.argsort(-biased, axis=1, kind="stable")[:, : TOP_K + 1]
    if swap:
        idx[:, TOP_K - 1] = idx[:, TOP_K]
    idx = idx[:, :TOP_K]
    picked = np.take_along_axis(scores, idx, axis=1)
    weight = _f16(picked / picked.sum(axis=1, keepdims=True) * ROUTED_SCALING)
    return idx, weight


def selection_margin(case: dict[str, np.ndarray]) -> float:
    """Smallest gap between a row's k-th and (k+1)-th biased score: a
    selection flips only where an error exceeds it."""
    x = case["x"].astype(np.float64)
    logits = x @ case["gate_weight"].astype(np.float64).T
    biased = 1.0 / (1.0 + np.exp(-logits)) + case["bias"].astype(np.float64)
    ordered = -np.sort(-biased, axis=1)
    return float((ordered[:, TOP_K - 1] - ordered[:, TOP_K]).min())


# The prefill router's scores against float64: its logits are HMX's fp16
# (a half ulp is 2^-11 of a logit within 16), which moves a sigmoid score by
# at most a quarter of that.
_PREFILL_SCORE_TOL = 2.0e-3


def prefill_router_report(
    case: dict[str, np.ndarray],
    scratch: np.ndarray,
    scores_off: int,
    idx_off: int,
) -> tuple[bool, str, np.ndarray]:
    """Grades the prefill router's scores and selections against float64.

    Passes when every score is within `_PREFILL_SCORE_TOL` and every row
    whose selected set differs from the float64 one has a selection margin
    (`selection_margin` of that row) under twice the largest score error, so
    that only a near tie can flip, in at most one row in a hundred. Returns
    the verdict, a one-line summary and the rows that select the float64
    set, which the layer partial is graded on."""
    tokens = case["x"].shape[0]
    x = case["x"].astype(np.float64)
    logits = x @ case["gate_weight"].astype(np.float64).T
    scores = 1.0 / (1.0 + np.exp(-logits))
    biased = scores + case["bias"].astype(np.float64)
    ordered = -np.sort(-biased, axis=1)
    margin = ordered[:, TOP_K - 1] - ordered[:, TOP_K]
    got = (
        scratch[scores_off : scores_off + tokens * EXPERTS * 4]
        .view(np.float32)
        .reshape(tokens, EXPERTS)
    )
    got_idx = (
        scratch[idx_off : idx_off + tokens * TOP_K * 4]
        .view(np.int32)
        .reshape(tokens, TOP_K)
    )
    err = float(np.abs(got.astype(np.float64) - scores).max())
    same = (np.sort(got_idx, axis=1) == np.sort(route(case)[0], axis=1)).all(
        axis=1
    )
    flipped = margin[~same]
    worst = float(flipped.max()) if flipped.size else 0.0
    ok = (
        err <= _PREFILL_SCORE_TOL
        and (flipped.size == 0 or worst < 2 * err)
        and flipped.size <= max(1, tokens // 100)
    )
    line = (
        f"  router T{tokens}: score max_abs={err:.3e}"
        f" (tol {_PREFILL_SCORE_TOL:g}); {flipped.size} of {tokens} rows"
        f" select another set, largest float64 margin {worst:.3e}"
        f" (bound {2 * err:.3e}) -> {'PASS' if ok else 'FAIL'}"
    )
    return ok, line, same


def reference(case: dict[str, np.ndarray], swap: bool = False) -> np.ndarray:
    """The layer partial `[T, hidden]` as float32 (fp16 values), over the
    selection `route(case, swap)`."""
    x = case["x"].astype(np.float64)
    idx, weight = route(case, swap)

    sg = _unpack(case["shared_gate"], SHARED_DIM, HIDDEN, False)
    su = _unpack(case["shared_up"], SHARED_DIM, HIDDEN, False)
    sd = _unpack(case["shared_down"], HIDDEN, SHARED_DIM, False)
    shared = _f16(_swiglu(_f16(x @ sg.T), _f16(x @ su.T)) @ sd.T)

    # Tokens grouped by expert: one decode and three matrix products per
    # expert, however many rows it holds.
    acc = np.zeros_like(shared)
    for e in np.unique(idx):
        tokens, slots = np.nonzero(idx == e)
        eg = _unpack(case["experts_gate"][e], MOE_DIM, HIDDEN, True)
        eu = _unpack(case["experts_up"][e], MOE_DIM, HIDDEN, True)
        ed = _unpack(case["experts_down"][e], HIDDEN, MOE_DIM, True)
        rows = x[tokens]
        act = _swiglu(_f16(rows @ eg.T), _f16(rows @ eu.T))
        acc[tokens] += weight[tokens, slots][:, None] * _f16(act @ ed.T)
    routed = _f16(acc)
    return _f16(routed + shared).astype(np.float32)


def _ulps(got: np.ndarray, ref: np.ndarray) -> float:
    """Largest `|got - ref|` in fp16 ulps of `ref`."""
    ref16 = ref.astype(np.float16)
    ulp = np.spacing(np.abs(ref16)).astype(np.float64)
    ulp = np.maximum(ulp, np.spacing(np.float16(0)).astype(np.float64))
    diff = np.abs(got.astype(np.float64) - ref16.astype(np.float64))
    return float((diff / ulp).max()) if diff.size else 0.0


def prefill_chain_report(
    tokens: int,
    scratch: np.ndarray,
    act_off: int,
    partials_off: int,
    shared_off: int,
    gate: np.ndarray,
    up: np.ndarray,
    down: np.ndarray,
    shared_gate: np.ndarray,
    shared_up: np.ndarray,
    shared_down: np.ndarray,
    bit_exact_shared: bool,
    case: dict[str, np.ndarray],
) -> tuple[bool, str]:
    """Grades the prefill body's stages against the separate ops' products
    on the same operands.

    `gate`/`up` are `matmul.grouped.ragged.mxfp4` over the body's
    expert-order rows, `down` the same op over the body's activated rows,
    `shared_*` the MXFP8 matmuls the same way. The activation is the clamped
    SwiGLU of the products in float64 (the graph's math): the routed one must
    be within one fp16 ulp of it, the shared one within 4e-3 of its peak (the
    matmul op's tile depth `KC` follows its row count, so at 1024 rows its
    products differ from the body's 128-row tiles in the fp16 accumulation
    order). Each down product must equal the body's bit for bit (same tile
    kernel, same operands), the shared one only when the matmul op is not on
    its few-row GEMV band (`bit_exact_shared`), else within 2e-3 of its peak.
    """
    total = tokens * TOP_K
    act = scratch[
        act_off : act_off + (total * MOE_DIM + tokens * SHARED_DIM) * 2
    ]
    act = act.view(np.float16)
    act_e = act[: total * MOE_DIM].reshape(total, MOE_DIM)
    act_s = act[total * MOE_DIM :].reshape(tokens, SHARED_DIM)
    partials = (
        scratch[partials_off : partials_off + total * HIDDEN * 2]
        .view(np.float16)
        .reshape(total, HIDDEN)
    )
    shared = (
        scratch[shared_off : shared_off + tokens * HIDDEN * 2]
        .view(np.float16)
        .reshape(tokens, HIDDEN)
    )
    ref_e = _swiglu(gate.astype(np.float64), up.astype(np.float64))
    ref_s = _swiglu(
        shared_gate.astype(np.float64), shared_up.astype(np.float64)
    )
    x = case["x"].astype(np.float64)
    sg = _unpack(case["shared_gate"], SHARED_DIM, HIDDEN, False)
    su = _unpack(case["shared_up"], SHARED_DIM, HIDDEN, False)
    gold_s = _swiglu(_f16(x @ sg.T), _f16(x @ su.T))
    gold_peak = float(np.abs(gold_s).max())
    body_vs_gold = (
        float(np.abs(act_s.astype(np.float64) - gold_s).max()) / gold_peak
    )
    chain_vs_gold = float(np.abs(ref_s - gold_s).max()) / gold_peak
    body_vs_chain = (
        float(np.abs(act_s.astype(np.float64) - ref_s).max()) / gold_peak
    )
    act_e_ulp = _ulps(act_e, ref_e)
    act_e_diff = int(
        (act_e.astype(np.float64) != ref_e.astype(np.float16)).sum()
    )
    act_s_differ = int(
        (act_s.astype(np.float64) != ref_s.astype(np.float16)).sum()
    )
    down_same = bool(
        np.array_equal(partials.view(np.uint16), down.view(np.uint16))
    )
    shared_same = bool(
        np.array_equal(shared.view(np.uint16), shared_down.view(np.uint16))
    )
    shared_err = float(
        np.abs(shared.astype(np.float64) - shared_down.astype(np.float64)).max()
    )
    shared_peak = float(np.abs(shared_down.astype(np.float64)).max())
    shared_ok = shared_same or (
        not bit_exact_shared and shared_err <= 2e-3 * shared_peak
    )
    ok = act_e_ulp <= 1.0 and body_vs_chain <= 4e-3 and down_same and shared_ok
    line = (
        f"chain T{tokens}: act_routed max {act_e_ulp:.2f} ulp "
        f"({act_e_diff}/{act_e.size} differ), act_shared max abs diff "
        f"{body_vs_chain:.1e} of peak ({act_s_differ}/{act_s.size} differ), "
        f"routed down bit-identical="
        f"{down_same}, shared down bit-identical={shared_same} "
        f"(max abs {shared_err:.3e}); shared act vs float64, max abs over peak: "
        f"body {body_vs_gold:.1e}, separate ops {chain_vs_gold:.1e} "
        f"-> {'PASS' if ok else 'FAIL'}"
    )
    return ok, line
