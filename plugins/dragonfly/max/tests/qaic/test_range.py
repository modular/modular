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
"""Dragonfly graph coverage for `mo.range`.

The graph compiler folds a range whose bounds are constants when it is an
integer range or small, so the kernel itself runs only on ranges whose bounds
arrive at run time. `test_range_kernel` gives every case its bounds that way.
`test_range_model_literals` builds the FLUX.2 and gpt-oss ranges as the models
do, with literal bounds, folded or not.
"""

import math

import numpy as np
import pytest
from max.driver import CPU, Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import DeviceRef, Dim, Graph, TensorType, ops

# (label, start, stop, step) per dtype.
CASES: dict[DType, list[tuple[str, float, float, float]]] = {
    DType.float32: [
        ("FLUX.2 timestep exponent", 0, 128, 1),
        ("FLUX.2 RoPE axis exponent", 0, 32, 2),
        ("gpt-oss YaRN position table", 0, 131072, 1),
        ("odd length from an offset", 3, 40, 1),
        ("fractional step", 0, 5, 0.5),
        ("negative step", 10, -27, -1),
        ("one value", 7, 8, 1),
    ],
    DType.float64: [
        ("gpt-oss YaRN base frequencies", 0, 64, 2),
        ("odd length", 0, 37, 1),
        ("negative fractional step", 1, -1, -0.25),
    ],
    DType.int64: [
        ("gpt-oss YaRN ramp mask", 0, 32, 1),
        ("odd length with a step", 0, 36, 3),
        ("negative step", 4, -33, -1),
    ],
    DType.uint32: [
        ("FLUX.2 position ids", 0, 4608, 1),
        ("odd length", 0, 37, 1),
    ],
    DType.int32: [
        ("odd length", 0, 37, 1),
        ("negative step", 5, -32, -1),
    ],
    DType.float16: [
        ("short", 0, 64, 1),
        ("fractional step", 1, 8, 0.25),
    ],
}


def _length(start: float, stop: float, step: float) -> int:
    return max(0, math.ceil((stop - start) / step))


def _expected(
    dtype: DType, start: float, stop: float, step: float
) -> np.ndarray:
    """Returns `start + step * i` computed in `dtype`, as the stock kernel
    computes it."""
    np_dtype = dtype.to_numpy()
    iota = np.arange(_length(start, stop, step)).astype(np_dtype)
    return (np_dtype.type(start) + np_dtype.type(step) * iota).astype(np_dtype)


def _runtime_bounds_model(dev: Accelerator, dtype: DType) -> Model:
    """Compiles a range whose bounds and length are graph inputs."""
    cpu = DeviceRef.CPU()
    types = [TensorType(dtype, [], device=cpu) for _ in range(3)]
    with Graph(f"qaic_range_runtime_{dtype}", input_types=types) as graph:
        start, stop, step = (value.tensor for value in graph.inputs)
        graph.output(
            ops.range(
                start,
                stop,
                step,
                out_dim=Dim("length"),
                dtype=dtype,
                device=DeviceRef.from_device(dev),
            )
        )
    return InferenceSession(devices=[CPU(), dev]).load(graph)


@pytest.mark.parametrize(
    "dtype", list(CASES), ids=[str(dtype) for dtype in CASES]
)
def test_range_kernel(dtype: DType) -> None:
    """Runs the dragonfly kernel on each range of `dtype`, its bounds given at run
    time so the graph compiler can't fold it."""
    dev = Accelerator(0)
    model = _runtime_bounds_model(dev, dtype)
    np_dtype = dtype.to_numpy()
    failures = []
    for label, start, stop, step in CASES[dtype]:
        (result,) = model.execute(
            *(
                Buffer.from_numpy(np.array(value, dtype=np_dtype))
                for value in (start, stop, step)
            )
        )
        assert isinstance(result, Buffer)
        actual = result.to_numpy()
        expected = _expected(dtype, start, stop, step)
        if actual.shape != expected.shape or not np.array_equal(
            actual, expected
        ):
            failures.append(
                f"{label} range({start}, {stop}, {step}): got {actual[:8]}..."
                f" shape {actual.shape}, want {expected[:8]}... shape"
                f" {expected.shape}"
            )
    assert not failures, "\n".join(failures)


def test_range_model_literals() -> None:
    """Builds the FLUX.2 and gpt-oss ranges with literal bounds, as the models
    do, including FLUX.2's position ids over a length known only at run time,
    broadcast over the batch."""
    dev = Accelerator(0)
    dev_ref = DeviceRef.from_device(dev)
    literal = [
        (DType.float32, 0, 128, 1),
        (DType.float32, 0, 32, 2),
        (DType.float32, 0, 131072, 1),
        (DType.float64, 0, 64, 2),
        (DType.int64, 0, 32, 1),
    ]
    seq_len, batch = 4608, 2
    types = [TensorType(DType.uint32, ["seq_len"], device=dev_ref)]
    with Graph("qaic_range_model_literals", input_types=types) as graph:
        (tokens,) = graph.inputs
        length = tokens.tensor.shape[0]
        position_ids = ops.range(
            0, length, 1, out_dim=length, dtype=DType.uint32, device=dev_ref
        )
        broadcast = ops.broadcast_to(
            ops.unsqueeze(position_ids, 0), [batch, length]
        )
        graph.output(
            ops.reshape(broadcast, [batch * length]),
            *(
                ops.range(start, stop, step, dtype=dtype, device=dev_ref)
                for dtype, start, stop, step in literal
            ),
        )
    model = InferenceSession(devices=[dev]).load(graph)
    flat, *results = model.execute(
        Buffer.from_numpy(np.zeros(seq_len, dtype=np.uint32)).to(dev)
    )
    assert isinstance(flat, Buffer)
    np.testing.assert_array_equal(
        flat.to_numpy(), np.tile(np.arange(seq_len, dtype=np.uint32), batch)
    )
    for (dtype, start, stop, step), result in zip(
        literal, results, strict=True
    ):
        assert isinstance(result, Buffer)
        np.testing.assert_array_equal(
            result.to_numpy(), _expected(dtype, start, stop, step)
        )


def test_range_empty() -> None:
    """Produces an empty range, its bounds given at run time, without failing
    the launch."""
    dev = Accelerator(0)
    model = _runtime_bounds_model(dev, DType.float32)
    (result,) = model.execute(
        *(Buffer.from_numpy(np.array(v, dtype=np.float32)) for v in (0, 0, 1))
    )
    assert isinstance(result, Buffer)
    assert result.to_numpy().shape == (0,)
