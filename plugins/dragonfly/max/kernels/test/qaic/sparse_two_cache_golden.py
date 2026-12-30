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
"""Numpy goldens for `attention/sparse_two_cache.mojo`.

The index list follows the GPU graph ops `csa2.window_entries`,
`csa2.leaf_slots` and `csa2.index_list_ops` term for term; the attention and
the window record follow `csa2_attention` and the window store in float64.
"""

from __future__ import annotations

import numpy as np

PAGE = 128
DIM = 512
WINDOW = 128
MAX_COMP = 512
WIDTH = WINDOW + MAX_COMP
ROPE = 64
SCALE = DIM**-0.5
EPS = 1e-20


def empty(shape: object, dtype: str) -> np.ndarray:
    return np.zeros(tuple(int(d) for d in shape), dtype=dtype)


def _lut(rng: np.random.Generator, pages: list[int], blocks: int) -> np.ndarray:
    """A `[batch, max(pages)]` table of distinct, scattered block ids."""
    width = max(pages)
    ids = rng.permutation(blocks)[: sum(pages)]
    lut = np.zeros((len(pages), width), np.uint32)
    at = 0
    for b, n in enumerate(pages):
        lut[b, :n] = ids[at : at + n]
        at += n
    return lut


def _slots(
    lut: np.ndarray,
    request: np.ndarray,
    entry: np.ndarray,
    layers: int,
    layer: int,
) -> np.ndarray:
    """`csa2.leaf_slots`: `(block * layers + layer) * 128 + e % 128`, -1 below 0."""
    e = np.maximum(entry, 0)
    block = lut[request, e // PAGE].astype(np.int64)
    slot = (block * layers + layer) * PAGE + e % PAGE
    return np.where(entry >= 0, slot, -1).astype(np.int32)


def _rows(q_lens: list[int], cache_lens: list[int]) -> tuple[np.ndarray, ...]:
    offsets = np.concatenate([[0], np.cumsum(q_lens)]).astype(np.uint32)
    request = np.repeat(np.arange(len(q_lens)), q_lens)
    positions = np.concatenate(
        [np.arange(c, c + n) for c, n in zip(cache_lens, q_lens, strict=True)]
    ).astype(np.int64)
    return offsets, request, positions


def case(
    q_lens: list[int],
    cache_lens: list[int],
    ratio: int,
    k: int,
    heads: int = 8,
    seed: int = 0,
    window_layers: int = 3,
    window_layer: int = 1,
    comp_layers: int = 2,
    comp_layer: int = 1,
) -> dict[str, np.ndarray | int]:
    """Inputs and goldens of one ragged batch.

    `ratio` 0 is a window-only layer. Every selection names `k` entries: the
    closed groups a row sees, a random subset, then -1.
    """
    rng = np.random.default_rng(seed)
    offsets, request, positions = _rows(q_lens, cache_lens)
    total = int(offsets[-1])
    ends = [c + n for c, n in zip(cache_lens, q_lens, strict=True)]
    w_pages = [-(-e // PAGE) for e in ends]
    w_blocks = sum(w_pages) + 3
    window_lut = _lut(rng, w_pages, w_blocks)
    window = (
        rng.standard_normal((w_blocks, 1, window_layers, PAGE, 1, DIM)) * 0.5
    ).astype(np.float16)
    has_comp = ratio > 0
    r = max(ratio, 1)
    c_pages = [max(1, -(-(e // r) // PAGE)) for e in ends]
    c_blocks = sum(c_pages) + 2
    comp_lut = _lut(rng, c_pages, c_blocks)
    comp = (
        rng.standard_normal((c_blocks, 1, comp_layers, PAGE, 1, DIM)) * 0.5
    ).astype(np.float16)
    kk = max(k, 1)
    selected = np.full((total, kk), -1, np.int32)
    if has_comp:
        for t in range(total):
            closed = (int(positions[t]) + 1) // ratio
            n = min(k, closed)
            groups = rng.permutation(closed)[:n]
            selected[t, :n] = groups * ratio + ratio - 1

    # Index list, as `csa2.index_list_ops`.
    entries = positions[:, None] - np.arange(WINDOW)[None, :]
    idx = np.full((total, WIDTH), -1, np.int32)
    idx[:, :WINDOW] = _slots(
        window_lut, request[:, None], entries, window_layers, window_layer
    )
    if has_comp:
        group = np.where(selected >= 0, selected // ratio, -1)
        idx[:, WINDOW : WINDOW + kk] = _slots(
            comp_lut, request[:, None], group, comp_layers, comp_layer
        )

    q = (rng.standard_normal((total, heads, DIM)) * 0.5).astype(np.float16)
    sinks = (rng.standard_normal(heads) * 2.0).astype(np.float16)
    window_rows = window.reshape(-1, DIM).astype(np.float64)
    comp_rows = comp.reshape(-1, DIM).astype(np.float64)
    out = np.zeros((total, heads, DIM), np.float64)
    out_nosink = np.zeros((total, heads, DIM), np.float64)
    for t in range(total):
        w = idx[t, :WINDOW]
        c = idx[t, WINDOW:]
        keys = np.concatenate([window_rows[w[w >= 0]], comp_rows[c[c >= 0]]])
        s = SCALE * (q[t].astype(np.float64) @ keys.T)
        m = np.maximum(s.max(axis=1), sinks.astype(np.float64))
        p = np.exp(s - m[:, None])
        denom = p.sum(axis=1) + np.exp(sinks.astype(np.float64) - m)
        out[t] = (p @ keys) / denom[:, None]
        out_nosink[t] = (p @ keys) / p.sum(axis=1)[:, None]

    # Window store: RMSNorm over 512, times gamma, RoPE on the last 64 at p.
    kv = (rng.standard_normal((total, DIM)) * 3.0).astype(np.float16)
    gamma = (1.0 + 0.1 * rng.standard_normal(DIM)).astype(np.float16)
    max_pos = max(ends) + 1
    inv = 1.0 / (10000.0 ** (np.arange(0, ROPE, 2) / ROPE))
    ang = np.arange(max_pos)[:, None] * inv[None, :]
    freqs = np.stack([np.cos(ang), np.sin(ang)], axis=-1).reshape(max_pos, ROPE)
    freqs = freqs.astype(np.float32)
    x = kv.astype(np.float64)
    normed = x / np.sqrt((x * x).mean(axis=1, keepdims=True) + EPS)
    normed *= gamma.astype(np.float64)[None, :]
    tail = normed[:, DIM - ROPE :].reshape(total, ROPE // 2, 2)
    f = freqs[positions].astype(np.float64).reshape(total, ROPE // 2, 2)
    cos, sin = f[..., 0], f[..., 1]
    re, im = tail[..., 0], tail[..., 1]
    rot = np.stack([re * cos - im * sin, re * sin + im * cos], axis=-1)
    record = normed.copy()
    record[:, DIM - ROPE :] = rot.reshape(total, ROPE)
    store_slots = _slots(
        window_lut, request, positions, window_layers, window_layer
    )

    return {
        "row_offsets": offsets,
        "cache_lengths": np.asarray(cache_lens, np.uint32),
        "window": window,
        "comp": comp,
        "window_lut": window_lut,
        "comp_lut": comp_lut,
        "selected": selected,
        "k": kk,
        "idx": idx,
        "q": q,
        "sinks": sinks,
        "out_ref": out,
        "out_nosink": out_nosink,
        "kv": kv,
        "gamma": gamma,
        "freqs": freqs,
        "record_ref": record,
        "store_slots": store_slots,
        "window_layers": window_layers,
        "window_layer": window_layer,
        "comp_layers": comp_layers,
        "comp_layer": comp_layer,
        "ratio": ratio,
    }


_CASES = {
    # Decode rows, smallest first: position 0, a partial window, a prime past
    # the window, then a ragged batch.
    "decode_p0_r2": ([1], [0], 2, 512),
    "decode_p37_r1": ([1], [37], 1, 512),
    "decode_p1031_r2": ([1], [1030], 2, 512),
    "decode_ragged_r1": ([1, 1, 1], [4, 300, 1030], 1, 512),
    "decode_ragged_window_only": ([1, 1], [130, 6], 0, 0),
    "decode_p2053_r1_k512": ([1], [2052], 1, 512),
    # Prefill: a prime run from an empty cache, then a ragged mix on caches.
    "prefill_T37_r2": ([37], [0], 2, 512),
    "prefill_ragged_r1": ([131, 7, 61], [0, 509, 1200], 1, 512),
    "prefill_T263_r2_k97": ([263], [700], 2, 97),
}


def named(name: str) -> dict[str, np.ndarray | int]:
    q_lens, cache_lens, ratio, k = _CASES[name]
    return case(q_lens, cache_lens, ratio, k, seed=len(name))


def cache_rows(cache: np.ndarray, slots: np.ndarray) -> np.ndarray:
    return cache.reshape(-1, DIM)[slots]


def report(
    name: str,
    got: np.ndarray,
    ref: np.ndarray,
    atol: float,
    rtol: float,
    max_rel_rms: float = 1.0,
) -> tuple[bool, str]:
    """Passes when every element is finite and within `atol + rtol * |ref|`,
    and the relative RMS error is at most `max_rel_rms`."""
    got64 = np.asarray(got, np.float64)
    ref64 = np.asarray(ref, np.float64)
    err = np.abs(got64 - ref64)
    finite = bool(np.isfinite(got64).all())
    norm = float(np.linalg.norm(ref64))
    rel_rms = float(np.linalg.norm(got64 - ref64) / norm) if norm else 0.0
    ok = (
        finite
        and bool((err <= atol + rtol * np.abs(ref64)).all())
        and rel_rms <= max_rel_rms
    )
    line = (
        f"{name}: max_abs={float(err.max()) if err.size else 0.0:.3e} "
        f"rel_rms={rel_rms:.3e} finite={finite} "
        f"{'PASS' if ok else 'FAIL'}"
    )
    return ok, line


def exact(name: str, got: np.ndarray, ref: np.ndarray) -> tuple[bool, str]:
    differing = int((np.asarray(got) != np.asarray(ref)).sum())
    return (
        differing == 0,
        f"{name}: differing={differing} {'PASS' if differing == 0 else 'FAIL'}",
    )


def stored_window(inputs: dict[str, np.ndarray | int]) -> np.ndarray:
    """The window cache after the store: every stored slot holds its record."""
    window = np.asarray(inputs["window"]).astype(np.float64).reshape(-1, DIM)
    window[np.asarray(inputs["store_slots"])] = inputs["record_ref"]
    return window


def rel_rms(got: np.ndarray, ref: np.ndarray) -> float:
    """`||got - ref|| / ||ref||`, for the negative control."""
    ref64 = np.asarray(ref, np.float64)
    return float(
        np.linalg.norm(np.asarray(got, np.float64) - ref64)
        / np.linalg.norm(ref64)
    )
