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
"""Graph `ops.{sum,mean,max,min}` over any axis on one SoC.

The graph compiler lowers these to `mo.reduce.{add,max,min}`, whose reduced
axis is the one dimension that becomes 1 (a mean is the sum scaled by the
reciprocal of the axis length). GLM-5.3-Flash averages its four mHC streams
with `ops.mean(streams, axis=-2)` on `[total_seq_len, 4, 4096]`, so the
headline cases reduce axis -2 of that shape at T = 1, 64 and 2048 with a
symbolic first dimension, as the pipeline builds it. Each case is checked
against a float64 numpy reduction of the same (fp16 or fp32) input.

The last-axis cases are controls for the pre-existing row path. Every output
is also written to `TEST_UNDECLARED_OUTPUTS_DIR` as `<case>.npy`, so two runs
can be compared byte for byte.
"""

from __future__ import annotations

import functools
import os
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from max.driver import Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, TensorValue, ops

_GRAPH_OPS: dict[str, Callable[[TensorValue, int], TensorValue]] = {
    "sum": lambda x, axis: ops.sum(x, axis=axis),
    "mean": lambda x, axis: ops.mean(x, axis=axis),
    "max": lambda x, axis: ops.max(x, axis=axis),
    "min": lambda x, axis: ops.min(x, axis=axis),
}

_NUMPY_OPS: dict[str, Callable[[np.ndarray, int], np.ndarray]] = {
    "sum": lambda x, axis: x.sum(axis=axis, keepdims=True),
    "mean": lambda x, axis: x.mean(axis=axis, keepdims=True),
    "max": lambda x, axis: x.max(axis=axis, keepdims=True),
    "min": lambda x, axis: x.min(axis=axis, keepdims=True),
}

_DTYPES = {
    "f16": (DType.float16, np.float16),
    "f32": (DType.float32, np.float32),
}

# (rtol, atol) against the float64 reference. fp16: one or two roundings of
# the result to fp16 (relative 2^-11 each). fp32: fp32 accumulation, whose
# absolute error grows with the row length (4096 on the last-axis controls).
_TOLERANCE = {"f16": (2e-3, 1e-5), "f32": (1e-5, 1e-4)}


@functools.cache
def _session() -> tuple[InferenceSession, Accelerator]:
    accelerator = Accelerator(0)
    return InferenceSession(devices=[accelerator]), accelerator


def _run_case(
    name: str,
    op: str,
    dtype_key: str,
    graph_shape: list[int | str],
    axis: int,
    run_shapes: list[tuple[int, ...]],
    seed: int,
) -> None:
    session, accelerator = _session()
    dev = DeviceRef.from_device(accelerator)
    max_dtype, np_dtype = _DTYPES[dtype_key]
    with Graph(
        f"qaic_reduce_{name}",
        input_types=[TensorType(max_dtype, graph_shape, dev)],
    ) as graph:
        graph.output(_GRAPH_OPS[op](graph.inputs[0].tensor, axis))
    model = session.load(graph)

    rtol, atol = _TOLERANCE[dtype_key]
    rng = np.random.default_rng(seed)
    for shape in run_shapes:
        x = rng.standard_normal(shape).astype(np_dtype)
        expected = _NUMPY_OPS[op](x.astype(np.float64), axis)
        (result,) = model.execute(Buffer.from_numpy(x).to(accelerator))
        got = result.to_numpy()
        assert got.shape == expected.shape, (got.shape, expected.shape)
        assert got.dtype == np_dtype
        assert np.isfinite(got).all(), f"{name} {shape}: non-finite output"

        err = np.abs(got.astype(np.float64) - expected)
        max_abs = float(err.max())
        max_rel = float(max_abs / max(float(np.abs(expected).max()), 1e-30))
        tag = f"{name}_{'x'.join(str(d) for d in shape)}"
        print(
            f"[reduce-axis] {tag}: max_abs_err={max_abs:.3e} "
            f"max_rel_err={max_rel:.3e} (max_abs_err / max|ref|)"
        )
        out_dir = os.environ.get("TEST_UNDECLARED_OUTPUTS_DIR")
        if out_dir:
            np.save(Path(out_dir) / f"{tag}.npy", got)
        np.testing.assert_allclose(
            got.astype(np.float64), expected, rtol=rtol, atol=atol
        )


_STREAM_TOKENS = [(1, 4, 4096), (64, 4, 4096), (2048, 4, 4096)]


@pytest.mark.parametrize("dtype_key", ["f16", "f32"])
@pytest.mark.parametrize("op", ["mean", "sum"])
def test_streams_axis_m2(op: str, dtype_key: str) -> None:
    """The GLM mHC stream collapse: `[T, 4, 4096]` over axis -2."""
    _run_case(
        f"streams_{op}_{dtype_key}",
        op,
        dtype_key,
        ["total_seq_len", 4, 4096],
        -2,
        _STREAM_TOKENS,
        seed=701,
    )


@pytest.mark.parametrize("op", ["max", "min"])
def test_streams_axis_m2_max_min(op: str) -> None:
    _run_case(
        f"streams_{op}_f16",
        op,
        "f16",
        ["total_seq_len", 4, 4096],
        -2,
        [(64, 4, 4096)],
        seed=702,
    )


@pytest.mark.parametrize("dtype_key", ["f16", "f32"])
def test_axis0_sum(dtype_key: str) -> None:
    """Axis 0 of a 3-D tensor, with a row (100) that is not a multiple of the
    HVX vector width."""
    _run_case(
        f"axis0_sum_{dtype_key}",
        "sum",
        dtype_key,
        [8, 16, 100],
        0,
        [(8, 16, 100)],
        seed=703,
    )


def test_axis0_mean_f16() -> None:
    _run_case(
        "axis0_mean_f16", "mean", "f16", [16, 8, 256], 0, [(16, 8, 256)], 704
    )


@pytest.mark.parametrize("op,dtype_key", [("mean", "f16"), ("sum", "f32")])
def test_size1_axis(op: str, dtype_key: str) -> None:
    """A reduction over a size-1 axis (the graph folds it to a copy)."""
    _run_case(
        f"size1_{op}_{dtype_key}",
        op,
        dtype_key,
        ["total_seq_len", 1, 4096],
        -2,
        [(64, 1, 4096)],
        seed=705,
    )


# Last-axis controls: the row path that existed before non-last axes did.
@pytest.mark.parametrize(
    "op,dtype_key", [("sum", "f16"), ("sum", "f32"), ("max", "f16")]
)
def test_last_axis_streams(op: str, dtype_key: str) -> None:
    _run_case(
        f"last_{op}_{dtype_key}",
        op,
        dtype_key,
        ["total_seq_len", 4, 4096],
        -1,
        [(64, 4, 4096)],
        seed=706,
    )


@pytest.mark.parametrize(
    "op,dtype_key", [("sum", "f16"), ("mean", "f16"), ("sum", "f32")]
)
def test_last_axis_ragged(op: str, dtype_key: str) -> None:
    _run_case(
        f"last_ragged_{op}_{dtype_key}",
        op,
        dtype_key,
        [2, 3, 100],
        -1,
        [(2, 3, 100)],
        seed=707,
    )
