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
"""Checks for exercise 3."""

import time

import numpy as np
import pytest
from common import gelu_tanh_reference, load_impl, run_model
from max.driver import Accelerator, Buffer, Device
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import DeviceRef, Graph, TensorType, ops

ex3 = load_impl("ex3_custom_op")

# GPT-2 small's MLP width.
COLS = 3072


def time_model(
    model: Model, device: Device, *inputs: np.ndarray, iters: int = 10
) -> float:
    """Returns the median wall time of `model.execute` in milliseconds.

    Inputs are staged on device once, so the number covers kernel launches and
    execution, not host-to-device copies. The first run is a warmup.
    """
    buffers = [
        Buffer.from_numpy(x).to(dev)
        for x, dev in zip(inputs, model.input_devices, strict=True)
    ]
    model.execute(*buffers)
    device.synchronize()
    samples = []
    for _ in range(iters):
        start = time.perf_counter()
        model.execute(*buffers)
        device.synchronize()
        samples.append((time.perf_counter() - start) * 1e3)
    return float(np.median(samples))


def _inputs(rows: int, cols: int = COLS) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(rows)
    x = rng.uniform(-4, 4, (rows, cols)).astype(np.float16)
    bias = rng.uniform(-1, 1, cols).astype(np.float16)
    return x, bias


def _compile(op_name: str, cols: int = COLS) -> Model:
    dev = Accelerator(0)
    graph = ex3.build_custom_op_graph(dev, op_name, cols)
    return InferenceSession(devices=[dev]).load(graph)


def _check(out: np.ndarray, x: np.ndarray, bias: np.ndarray) -> None:
    assert out.shape == x.shape and out.dtype == np.float16
    expected = gelu_tanh_reference(x.astype(np.float32) + bias)
    np.testing.assert_allclose(out, expected, rtol=1e-2, atol=2e-2)


def test_naive_op() -> None:
    model = _compile("dragonfly_bias_gelu_naive")
    x, bias = _inputs(8)
    _check(run_model(model, x, bias)[0], x, bias)


# 5 rows: idle workers. 64: one row per worker. 200: several rows per worker.
@pytest.mark.parametrize("rows", [5, 64, 200])
def test_parallel_op(rows: int) -> None:
    model = _compile("dragonfly_bias_gelu")
    x, bias = _inputs(rows)
    _check(run_model(model, x, bias)[0], x, bias)


def test_parallel_op_rejects_ragged_cols() -> None:
    model = _compile("dragonfly_bias_gelu", cols=100)
    x, bias = _inputs(4, cols=100)
    with pytest.raises(Exception, match="multiple of"):
        run_model(model, x, bias)


def test_speed() -> None:
    """Reports naive vs parallel vs the graph compiler's generic kernel."""
    dev = Accelerator(0)
    x, bias = _inputs(64)

    dev_ref = DeviceRef.from_device(dev)
    with Graph(
        "generic_bias_gelu",
        input_types=[
            TensorType(DType.float16, ["rows", COLS], device=dev_ref),
            TensorType(DType.float16, [COLS], device=dev_ref),
        ],
    ) as graph:
        gx, gb = (v.tensor for v in graph.inputs)
        graph.output(ops.gelu(gx + gb, approximate="tanh"))
    generic = InferenceSession(devices=[dev]).load(graph)

    times = {
        "naive custom op": time_model(
            _compile("dragonfly_bias_gelu_naive"), dev, x, bias, iters=3
        ),
        "parallel custom op": time_model(
            _compile("dragonfly_bias_gelu"), dev, x, bias
        ),
        "generic fused elementwise": time_model(generic, dev, x, bias),
    }
    print(f"\ngelu_tanh(x + bias), x = fp16 [64, {COLS}]")
    for name, ms in times.items():
        print(f"  {name:28s} {ms:9.3f} ms")
    assert times["parallel custom op"] < times["naive custom op"]
