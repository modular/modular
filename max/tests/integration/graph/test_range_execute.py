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
"""Executes ops.range: literal bounds that step doesn't divide evenly, lengths
that range's shape function computes from constant or run-time bounds, bounds
split out of one run-time tensor, and a run-time step of zero."""

import numpy as np
import pytest
from max.driver import Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, ops


@pytest.mark.parametrize(
    "start, stop, step, dtype",
    [
        (0, 5, 2, DType.int32),
        (5, 0, -2, DType.int32),
        (0.0, 5.0, 2.0, DType.float32),
        (0.0, 1.0, 0.3, DType.float32),
    ],
)
def test_range_uneven_step(
    session: InferenceSession,
    start: float,
    stop: float,
    step: float,
    dtype: DType,
) -> None:
    with Graph("range_uneven", input_types=()) as graph:
        graph.output(
            ops.range(start, stop, step, dtype=dtype, device=DeviceRef.CPU())
        )
    result = session.load(graph).execute()[0]
    np.testing.assert_allclose(
        result.to_numpy(),
        np.arange(start, stop, step, dtype=dtype.to_numpy()),
        rtol=1e-6,
    )


def test_range_zero_step_raises(session: InferenceSession) -> None:
    """Checks that a step that is zero only at run time raises at execution."""
    scalar = TensorType(DType.int32, [], device=DeviceRef.CPU())
    with Graph(
        "range_zero_step", input_types=[scalar, scalar, scalar]
    ) as graph:
        start, stop, step = (v.tensor for v in graph.inputs)
        graph.output(
            ops.range(
                start,
                stop,
                step,
                out_dim="n",
                dtype=DType.int32,
                device=DeviceRef.CPU(),
            )
        )
    model = session.load(graph)
    with pytest.raises(RuntimeError, match="step must be non-zero"):
        model.execute(
            *(
                Buffer.from_numpy(np.array(v, dtype=np.int32))
                for v in (0, 10, 0)
            )
        )


def test_range_run_time_bound(session: InferenceSession) -> None:
    """Checks a float range whose limit is a graph input, so its length comes
    from range's shape function at run time.
    """
    with Graph(
        "range_run_time_bound",
        input_types=[TensorType(DType.float32, [], device=DeviceRef.CPU())],
    ) as graph:
        (limit,) = (v.tensor for v in graph.inputs)
        graph.output(
            ops.range(
                -4.5,
                limit,
                0.5,
                out_dim="n",
                dtype=DType.float32,
                device=DeviceRef.CPU(),
            )
        )
    model = session.load(graph)
    for stop in (0.0, 2.0):
        result = model.execute(
            Buffer.from_numpy(np.array(stop, dtype=np.float32))
        )[0]
        np.testing.assert_array_equal(
            result.to_numpy(), np.arange(-4.5, stop, 0.5, dtype=np.float32)
        )


def test_range_constant_bounds_symbolic_length(
    session: InferenceSession,
) -> None:
    """Checks a range of constants whose length is a symbolic dim, so the
    compiler computes it with range's shape function.
    """
    with Graph("range_symbolic_length", input_types=()) as graph:
        graph.output(
            ops.range(
                0.0,
                8.0,
                1.0,
                out_dim="n",
                dtype=DType.float32,
                device=DeviceRef.CPU(),
            )
        )
    result = session.load(graph).execute()[0]
    np.testing.assert_array_equal(
        result.to_numpy(), np.arange(8, dtype=np.float32)
    )


def test_range_bounds_split_from_tensor(session: InferenceSession) -> None:
    """Checks an int32 range whose start, stop and step are split out of one
    graph input and reshaped to scalars, so every bound is known only at run
    time.
    """
    with Graph(
        "range_bounds_split_from_tensor",
        input_types=[TensorType(DType.int32, [3], device=DeviceRef.CPU())],
    ) as graph:
        (bounds,) = (v.tensor for v in graph.inputs)
        start, stop, step = (
            ops.reshape(bound, []) for bound in ops.split(bounds, [1, 1, 1], 0)
        )
        graph.output(
            ops.range(
                start,
                stop,
                step,
                out_dim="n",
                dtype=DType.int32,
                device=DeviceRef.CPU(),
            )
        )
    model = session.load(graph)
    for bounds_np in ([-3, 3, 1], [-64, 60, 13], [40, -50, -7]):
        result = model.execute(
            Buffer.from_numpy(np.array(bounds_np, dtype=np.int32))
        )[0]
        assert isinstance(result, Buffer)
        np.testing.assert_array_equal(
            result.to_numpy(), np.arange(*bounds_np, dtype=np.int32)
        )
