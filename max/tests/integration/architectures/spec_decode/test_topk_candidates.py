# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Checks candidate selection against a stable sort."""

from __future__ import annotations

import numpy as np
import pytest
from max.driver import CPU, Accelerator, Buffer, accelerator_count
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType
from max.pipelines.speculative import unified_graph_ops
from max.pipelines.speculative.unified_graph_ops import (
    _pad_to_span,
    topk_candidates,
)

_CASES = {
    "served_vocab_at_limit": (151936, 64),
    "prime_padded": (10007, 16),
    "direct_2048": (2048, 16),
    "chunk_pair_4096": (4096, 16),
    "full_vocab_32": (32, 32),
    "small_divisor": (69581, 16),
}
_ROWS = 6


def _expected(x: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-x, axis=-1, kind="stable")[..., :k]
    return np.take_along_axis(x, order, axis=-1), order


def _run_case(
    device: DeviceRef, host: CPU | Accelerator, x: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray]:
    """Returns the graph's ``(values, ids)`` for one case."""
    x_t = TensorType(DType.float32, x.shape, device)
    with Graph("topk_candidates", input_types=[x_t]) as g:
        vals, ids = topk_candidates(g.inputs[0].tensor, k)
        g.output(vals, ids)
    model = InferenceSession(devices=[host]).load(g)
    out = model.execute(Buffer.from_numpy(x).to(host))
    return out[0].to_numpy(), out[1].to_numpy()


@pytest.fixture(scope="module")
def datasets() -> dict[tuple[int, int], np.ndarray]:
    """One tie-heavy fp32 row set per case, seeded per case."""
    return {
        (v, k): (
            np.round(
                np.random.default_rng(v * k)
                .standard_normal((_ROWS, v))
                .astype(np.float32)
                * 4
            )
            / 4
        )
        for v, k in _CASES.values()
    }


@pytest.mark.parametrize("vocab,k", _CASES.values(), ids=list(_CASES))
def test_matches_stable_argsort_on_cpu(
    datasets: dict[tuple[int, int], np.ndarray], vocab: int, k: int
) -> None:
    """The helper equals the oracle on every row, ties included."""
    x = datasets[(vocab, k)]
    vals, ids = _run_case(DeviceRef.CPU(), CPU(), x, k)
    want_vals, want_ids = _expected(x, k)
    np.testing.assert_array_equal(vals, want_vals)
    np.testing.assert_array_equal(ids, want_ids)


@pytest.mark.skipif(accelerator_count() == 0, reason="needs a GPU")
@pytest.mark.parametrize("vocab,k", _CASES.values(), ids=list(_CASES))
def test_matches_stable_argsort_on_gpu(
    datasets: dict[tuple[int, int], np.ndarray], vocab: int, k: int
) -> None:
    """The helper equals the oracle on every row, ties included."""
    x = datasets[(vocab, k)]
    vals, ids = _run_case(DeviceRef.GPU(), Accelerator(), x, k)
    want_vals, want_ids = _expected(x, k)
    np.testing.assert_array_equal(vals, want_vals)
    np.testing.assert_array_equal(ids, want_ids)


@pytest.mark.parametrize("use_gpu", [False, True], ids=["cpu", "gpu"])
def test_one_row_matches_stable_argsort(use_gpu: bool) -> None:
    if use_gpu and accelerator_count() == 0:
        pytest.skip("needs a GPU")
    host: CPU | Accelerator = Accelerator() if use_gpu else CPU()
    ref = DeviceRef.GPU() if use_gpu else DeviceRef.CPU()
    x = np.ones(4096, dtype=np.float32)
    x[-1] = 2
    vals, ids = _run_case(ref, host, x, 16)
    want_vals, want_ids = _expected(x, 16)
    np.testing.assert_array_equal(vals, want_vals)
    np.testing.assert_array_equal(ids, want_ids)


@pytest.mark.skipif(accelerator_count() == 0, reason="needs a GPU")
def test_nan_ranks_after_finite_on_gpu() -> None:
    """A NaN scores below every finite entry, as the docstring promises."""
    host = Accelerator()
    x = np.array([[2.0, np.nan]], dtype=np.float32)
    vals, ids = _run_case(DeviceRef.GPU(), host, x, 2)
    np.testing.assert_array_equal(ids, [[0, 1]])
    np.testing.assert_array_equal(vals, [[2.0, -np.inf]])


@pytest.mark.parametrize("use_gpu", [False, True], ids=["cpu", "gpu"])
@pytest.mark.parametrize(
    "vocab,k,finite",
    [
        pytest.param(32, 2, False, id="direct_sparse"),
        pytest.param(4096, 2, False, id="chunked_sparse"),
        pytest.param(4096, 2, True, id="chunked_finite"),
        pytest.param(65537, 63, False, id="padded_merge"),
    ],
)
def test_candidate_ids(use_gpu: bool, vocab: int, k: int, finite: bool) -> None:
    _check_candidate_ids(use_gpu, vocab, k, finite)


@pytest.mark.parametrize("k", [65, 1025], ids=["above_warp_cap", "native_sort"])
def test_candidate_ids_wide_k_cpu(k: int) -> None:
    _check_candidate_ids(False, 2051, k, False)


def _check_candidate_ids(
    use_gpu: bool, vocab: int, k: int, finite: bool
) -> None:
    if use_gpu and accelerator_count() == 0:
        pytest.skip("needs a GPU")
    host: CPU | Accelerator = Accelerator() if use_gpu else CPU()
    ref = DeviceRef.GPU() if use_gpu else DeviceRef.CPU()
    if finite:
        x = np.ones((1, vocab), dtype=np.float32)
        x[0, -1] = 2
    else:
        x = np.full((4, vocab), -np.inf, dtype=np.float32)
        x[0, -1] = np.finfo(np.float32).min
        x[1, 0] = np.inf
        x[2, ::2] = np.nan
        x[3, 1::2] = -1
    vals, ids = _run_case(ref, host, x, k)
    want_vals, want_ids = _expected(np.where(np.isnan(x), -np.inf, x), k)
    np.testing.assert_array_equal(ids, want_ids)
    np.testing.assert_array_equal(vals, want_vals)


def test_aligned_row_pads_to_nothing() -> None:
    """A span-aligned row pads to its own length, not a full span more."""
    with Graph(
        "pad_aligned",
        input_types=[
            TensorType(DType.float32, [2, 2048], DeviceRef.CPU()),
            TensorType(DType.int64, [2, 2048], DeviceRef.CPU()),
        ],
    ) as graph:
        scores, indices = (arg.tensor for arg in graph.inputs)
        vals = _pad_to_span(scores, float("-inf"))
        ids = _pad_to_span(indices, 2048)
        graph.output(vals, ids)
    assert vals is scores
    assert ids is indices


def test_empty_selection() -> None:
    with Graph(
        "empty_selection",
        input_types=[TensorType(DType.float32, [2, 8], DeviceRef.CPU())],
    ) as graph:
        vals, ids = topk_candidates(graph.inputs[0].tensor, 0)
        graph.output(vals, ids)
    assert list(vals.shape) == list(ids.shape) == [2, 0]
    assert vals.dtype == DType.float32
    assert ids.dtype == DType.int64
    assert "rmo.top_k" not in str(graph)


@pytest.mark.parametrize(
    "device,k,message",
    [
        pytest.param(
            DeviceRef.CPU(), -1, "between 0 and 65", id="negative_cpu"
        ),
        pytest.param(
            DeviceRef.GPU(), 66, "between 0 and 65", id="past_vocab_gpu"
        ),
        pytest.param(DeviceRef.GPU(), 65, "at most 64", id="wide_k_gpu"),
    ],
)
def test_rejected_width(device: DeviceRef, k: int, message: str) -> None:
    with Graph(
        "rejected_width",
        input_types=[TensorType(DType.float32, [65], device)],
    ) as graph:
        with pytest.raises(ValueError, match=message):
            topk_candidates(graph.inputs[0].tensor, k)


def test_public_exports() -> None:
    assert {"shift_corrected_tokens", "topk_candidates"} <= set(
        unified_graph_ops.__all__
    )
