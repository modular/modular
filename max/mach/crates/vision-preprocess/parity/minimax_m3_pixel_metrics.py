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
"""Numerical gates shared by pixel measurements and their regression tests."""

from __future__ import annotations

from typing import TypedDict

import numpy as np
import numpy.typing as npt

RAW_ATOL = 5e-4
UINT8_ATOL = 1.0
# Exhaustive adjacent-level CLIP/bf16 bound; see
# max/mach/docs/models/minimax-m3.md#image-preprocessing-parity.
IMAGE_ATOL = 0.01953125
# One bf16 bin at normalized magnitude [2, 4); raw error is gated separately.
VIDEO_ATOL = 0.015625
EMBEDDING_COSINE_MIN = 0.999


class PixelStats(TypedDict):
    count: int
    different: int
    max_abs: float
    worst_pair: list[float]
    nonzero_quantiles: list[float]
    quantiles: list[float]


class EmbeddingStats(TypedDict):
    min_token_cosine: float
    global_cosine: float


def embedding_stats(
    actual: npt.NDArray[np.floating], expected: npt.NDArray[np.floating]
) -> EmbeddingStats:
    """Measures per-token and flattened global encoder cosine similarity."""
    compare(actual, expected, None)
    if actual.ndim != 2:
        raise AssertionError("expected token-by-feature embeddings")
    a, b = actual.astype(np.float64), expected.astype(np.float64)
    norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise AssertionError("nonfinite or zero-norm embedding")
    cosine = np.sum(a * b, axis=1) / norms
    result: EmbeddingStats = {
        "min_token_cosine": float(cosine.min()),
        "global_cosine": float(
            np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b))
        ),
    }
    return result


def compare_embeddings(
    actual: npt.NDArray[np.floating], expected: npt.NDArray[np.floating]
) -> EmbeddingStats:
    """Checks the global cosine contract used by MAX's vision golden tests."""
    result = embedding_stats(actual, expected)
    if result["global_cosine"] < EMBEDDING_COSINE_MIN:
        raise AssertionError(
            f"embedding cosine below {EMBEDDING_COSINE_MIN}: {result}"
        )
    return result


def compare(
    actual: npt.NDArray[np.floating],
    expected: npt.NDArray[np.floating],
    atol: float | None,
) -> PixelStats:
    """Checks finite, equally shaped arrays with absolute tolerance only."""
    if atol is not None and (not np.isfinite(atol) or atol < 0):
        raise ValueError("atol must be finite and nonnegative")
    if actual.shape != expected.shape or actual.size == 0:
        raise AssertionError(
            f"invalid shapes: {actual.shape}, {expected.shape}"
        )
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise AssertionError("nonfinite pixels")
    delta = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    nonzero = delta[delta != 0]
    worst = int(np.argmax(delta))
    stats: PixelStats = {
        "count": int(delta.size),
        "different": int(np.count_nonzero(delta)),
        "max_abs": float(delta.max()),
        "worst_pair": [float(actual.flat[worst]), float(expected.flat[worst])],
        "nonzero_quantiles": np.quantile(
            nonzero, [0.5, 0.99, 0.999, 1]
        ).tolist()
        if nonzero.size
        else [],
        "quantiles": np.quantile(delta, [0.5, 0.99, 0.999, 1]).tolist(),
    }
    if atol is not None and stats["max_abs"] > atol:
        raise AssertionError(f"atol={atol}, rtol=0: {stats}")
    return stats
