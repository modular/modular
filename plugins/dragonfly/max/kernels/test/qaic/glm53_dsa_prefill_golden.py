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
"""Goldens for the GLM-5.3-Flash DSA prefill bodies that have no kernel to
compare with: the indexer's `qs` from fp16 head logits, its `k_norm`, and the
head transposes. Float64 references over the same fp16 operands."""

from __future__ import annotations

from collections.abc import Iterable
from typing import SupportsInt

import numpy as np

HEADS = 32
HIDDEN = 4096
DIM = 128
LN_EPS = 1e-5


def same(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(np.array_equal(a, b))


def zeros(shape: Iterable[SupportsInt], dtype: str) -> np.ndarray:
    return np.zeros(tuple(int(x) for x in shape), dtype=np.dtype(dtype))


class QsCase:
    """`x [T, 4096]` fp16 (a normalized activation) and the 32 head weights
    `[32, 4096]` fp16."""

    def __init__(self, tokens: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        self.tokens = tokens
        self.x = rng.standard_normal((tokens, HIDDEN)).astype(np.float16)
        self.w = (rng.standard_normal((HEADS, HIDDEN)) * 0.02).astype(
            np.float16
        )
        self.x32 = self.x.astype(np.float32)
        self.w32 = self.w.astype(np.float32)
        self.head_scale = np.float32(HEADS**-0.5)
        self.dim_scale = np.float32(DIM**-0.5)
        self.ref = (
            (self.x.astype(np.float64) @ self.w.astype(np.float64).T)
            * float(self.head_scale)
            * float(self.dim_scale)
        )

    def check(self, got: np.ndarray, old: np.ndarray) -> tuple[bool, str]:
        got = got.reshape(self.tokens, HEADS)
        old = old.reshape(self.tokens, HEADS)
        peak = max(float(np.abs(self.ref).max()), 1e-30)
        err = float(np.abs(got.astype(np.float64) - self.ref).max()) / peak
        err_old = (
            float(np.abs(got.astype(np.float64) - old.astype(np.float64)).max())
            / peak
        )
        err_old_ref = (
            float(np.abs(old.astype(np.float64) - self.ref).max()) / peak
        )
        ok = err < 1e-5 and err_old < 1e-5 and bool(np.isfinite(got).all())
        return ok, (
            f"qs T={self.tokens}: max err / peak vs float64 {err:.2e} "
            f"(separate cast + router matmul + qs kernels: {err_old_ref:.2e}), "
            f"vs the separate ops {err_old:.2e} -> {'PASS' if ok else 'FAIL'}"
        )


def qs_case(tokens: int, seed: int) -> QsCase:
    return QsCase(tokens, seed)


class KNormCase:
    """`k_raw [T, 128]` fp16 and fp16 layer-norm parameters."""

    def __init__(self, tokens: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        self.tokens = tokens
        self.x = (rng.standard_normal((tokens, DIM)) * 3.0 + 0.7).astype(
            np.float16
        )
        self.gamma = (1.0 + 0.1 * rng.standard_normal(DIM)).astype(np.float16)
        self.beta = (0.05 * rng.standard_normal(DIM)).astype(np.float16)
        x = self.x.astype(np.float64)
        mean = x.mean(1, keepdims=True)
        var = ((x - mean) ** 2).mean(1, keepdims=True)
        self.ref = (x - mean) / np.sqrt(var + LN_EPS) * self.gamma.astype(
            np.float64
        ) + self.beta.astype(np.float64)

    def check(self, got: np.ndarray) -> tuple[bool, str]:
        got = got.reshape(self.tokens, DIM).astype(np.float64)
        err = np.abs(got - self.ref)
        bound = 2.5e-3 * np.abs(self.ref) + 2e-3
        ok = bool((err <= bound).all()) and bool(np.isfinite(got).all())
        return ok, (
            f"k_norm T={self.tokens}: max abs err vs float64 "
            f"{float(err.max()):.2e} (max err / bound "
            f"{float((err / bound).max()):.2f}) -> {'PASS' if ok else 'FAIL'}"
        )


def k_norm_case(tokens: int, seed: int) -> KNormCase:
    return KNormCase(tokens, seed)


class TransposeCase:
    """`src [T, H, E]` fp16 and its two layouts."""

    def __init__(self, tokens: int, heads: int, dim: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        self.tokens, self.heads, self.dim = tokens, heads, dim
        self.src = rng.standard_normal((tokens, heads, dim)).astype(np.float16)
        self.heads_major = np.ascontiguousarray(self.src.transpose(1, 0, 2))

    def check(
        self, name: str, got: np.ndarray, want: np.ndarray
    ) -> tuple[bool, str]:
        ok = bool(np.array_equal(got.reshape(want.shape), want))
        return ok, (
            f"{name} T={self.tokens} H={self.heads} E={self.dim}: exact "
            f"{ok} -> {'PASS' if ok else 'FAIL'}"
        )


def transpose_case(
    tokens: int, heads: int, dim: int, seed: int
) -> TransposeCase:
    return TransposeCase(tokens, heads, dim, seed)


def to_f16(a: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(a.astype(np.float16))


MLA_HEADS = 8
MLA_DIM = 512
MLA_PAGE = 128
SELECTION_WIDTH = 2051


def sparse_case(tokens: int, cache: int = 0) -> dict[str, np.ndarray]:
    """One sequence of `tokens` after `cache` cached ones. A row that sees at
    most `SELECTION_WIDTH` positions selects every one, in order; a longer row
    selects 512 random pools of 4 in a random (score) order, then its tail,
    as the k-pool indexer packs them."""
    rng = np.random.default_rng(1100 + tokens + cache)
    selection = np.full((tokens, SELECTION_WIDTH), -1, dtype=np.int32)
    for t in range(tokens):
        visible = cache + t + 1
        if visible <= SELECTION_WIDTH:
            selection[t, :visible] = np.arange(visible, dtype=np.int32)
            continue
        pools = visible // 4
        chosen = rng.permutation(pools)[:512]
        row = np.concatenate(
            [
                (chosen[:, None] * 4 + np.arange(4)).reshape(-1),
                np.arange(pools * 4, visible),
            ]
        )
        selection[t, : row.size] = row
    pages = -(-(cache + tokens) // MLA_PAGE)
    return {
        "q": (rng.standard_normal((tokens, MLA_HEADS, MLA_DIM)) * 0.5).astype(
            np.float16
        ),
        "pool": (
            rng.standard_normal((pages, 1, 1, MLA_PAGE, 1, MLA_DIM)) * 0.5
        ).astype(np.float16),
        "row_offsets": np.asarray([0, tokens], dtype=np.uint32),
        "cache_lengths": np.asarray([cache], dtype=np.uint32),
        "lut": rng.permutation(pages).astype(np.uint32)[None, :],
        "selection": selection,
    }


def check_sparse(
    tokens: int, cache: int, unit: int, own: np.ndarray, ref: np.ndarray
) -> tuple[bool, str]:
    identical = bool(np.array_equal(own.view(np.int16), ref.view(np.int16)))
    ok = (
        identical
        and bool(np.isfinite(own.astype(np.float32)).all())
        and bool(np.abs(own.astype(np.float32)).max() > 0)
    )
    return ok, (
        f"sparse MLA body on its own ring, in one module with the op, T={tokens}"
        f" after {cache} "
        f"({unit} cores per unit): bit-identical {identical} -> "
        f"{'PASS' if ok else 'FAIL'}"
    )
