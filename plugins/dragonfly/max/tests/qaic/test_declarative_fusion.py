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
"""End-to-end tests: elementwise ops fused into a declarative kernel's operands.

The graph compiler passes a fused operand to the device as one struct argument,
which the kernel receives as the fused tensor's device type. The kernels in
`declarative_fusion_ops` copy their input to their output, so each graph's
result comes from the ops fused into the copy, and no other kernel runs.
`matmul.declarative`, from the built `qaic` package, takes the same fused
output into each of its device bodies.
"""

import os
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from max.driver import Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import DeviceRef, Graph, TensorType, TensorValue, ops

_FUSION_KERNELS = Path(os.environ["MODULAR_QAIC_DECLARATIVE_FUSION_PATH"])
_SHAPE = (4, 32)


def _compile(
    graph: Graph, dev: Accelerator, tmp_path: Path
) -> tuple[Model, str]:
    """Compiles `graph` and returns the model and the Mojo the compiler wrote."""
    ir_output_dir = InferenceSession.debug.ir_output_dir
    InferenceSession.debug.ir_output_dir = str(tmp_path)
    try:
        model = InferenceSession(devices=[dev]).load(graph)
    finally:
        InferenceSession.debug.ir_output_dir = ir_output_dir
    emitted = "\n".join(p.read_text() for p in tmp_path.rglob("*.mojo"))
    return model, emitted


def _copy(name: str, x: TensorValue, dev_ref: DeviceRef) -> TensorValue:
    return ops.custom(
        name,
        device=dev_ref,
        values=[x],
        out_types=[TensorType(DType.float16, _SHAPE, device=dev_ref)],
    )[0].tensor


def _run(
    build: Callable[..., TensorValue],
    wrapper: str,
    tmp_path: Path,
    num_inputs: int = 2,
) -> list[np.ndarray]:
    """Builds a graph over `num_inputs` float16 inputs, checks that it launches
    one declarative kernel whose operand is `wrapper`, runs it, and returns the
    inputs and the result."""
    dev = Accelerator(0)
    dev_ref = DeviceRef.from_device(dev)
    rng = np.random.default_rng(seed=3)
    inputs = [
        rng.standard_normal(_SHAPE).astype(np.float16)
        for _ in range(num_inputs)
    ]
    with Graph(
        f"qaic_declarative_fusion_{wrapper}",
        input_types=[
            TensorType(DType.float16, _SHAPE, device=dev_ref)
            for _ in range(num_inputs)
        ],
        custom_extensions=[_FUSION_KERNELS],
    ) as graph:
        graph.output(build(dev_ref, *(x.tensor for x in graph.inputs)))

    model, emitted = _compile(graph, dev, tmp_path)
    assert emitted.count("mogg_launch_declarative[") == 1
    assert wrapper in emitted

    buffers = [
        Buffer.from_numpy(x).to(d)
        for x, d in zip(inputs, model.input_devices, strict=True)
    ]
    (result,) = model.execute(*buffers)
    return [*inputs, result.to_numpy()]


def test_fused_store(tmp_path: Path) -> None:
    """A bias add after the copy runs in the copy's fused store."""
    x, bias, out = _run(
        lambda d, x, b: _copy("declarative_copy_fused_store", x, d) + b,
        "_MoggOutputStoreFusionTensor",
        tmp_path,
    )
    np.testing.assert_allclose(out, x + bias, rtol=1e-3, atol=1e-3)


def test_fused_store_gelu(tmp_path: Path) -> None:
    """A bias add and a gelu after the copy run in the copy's fused store."""
    x, bias, out = _run(
        lambda d, x, b: ops.gelu(
            _copy("declarative_copy_fused_store", x, d) + b,
            approximate="tanh",
        ),
        "_MoggOutputStoreFusionTensor",
        tmp_path,
    )
    y = (x + bias).astype(np.float32)
    gelu = 0.5 * y * (1 + np.tanh(0.7978845608 * (y + 0.044715 * y**3)))
    np.testing.assert_allclose(out, gelu, rtol=2e-2, atol=2e-2)


def test_fused_load(tmp_path: Path) -> None:
    """A multiply before the copy runs in the copy's fused load."""
    x, y, out = _run(
        lambda d, x, y: _copy("declarative_copy_fused_load", x * y, d),
        "_MoggInputLoadFusionTensor",
        tmp_path,
    )
    np.testing.assert_allclose(out, x * y, rtol=1e-3, atol=1e-3)


def _gelu_tanh(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1 + np.tanh(0.7978845608 * (x + 0.044715 * x**3)))


@pytest.mark.parametrize("out_dtype", [DType.float16, DType.float32])
def test_matmul_fused_store(out_dtype: DType, tmp_path: Path) -> None:
    """A bias add, a gelu, a residual add and a cast after `matmul.declarative`
    run in its fused store, in each body it chooses on the device: the GEMV at
    1 row, the batched GEMV at 5, the HMX matmul at 37, and at 8192 the HMX
    matmul that packs B once into its workspace."""
    k, n = 768, 768
    dev = Accelerator(0)
    dev_ref = DeviceRef.from_device(dev)
    with Graph(
        f"qaic_declarative_matmul_fused_store_{out_dtype}",
        input_types=[
            TensorType(DType.float16, ("m", k), device=dev_ref),
            TensorType(DType.float16, (n, k), device=dev_ref),
            TensorType(DType.float16, (n,), device=dev_ref),
            TensorType(DType.float16, ("m", n), device=dev_ref),
        ],
    ) as graph:
        a, b, bias, residual = (x.tensor for x in graph.inputs)
        product = ops.custom(
            "matmul.declarative",
            device=dev_ref,
            values=[a, b],
            out_types=[
                TensorType(DType.float16, (a.shape[0], n), device=dev_ref)
            ],
            parameters={"transpose_b": True},
        )[0].tensor
        y = ops.gelu(product + bias, approximate="tanh") + residual
        graph.output(y.cast(out_dtype))

    model, emitted = _compile(graph, dev, tmp_path)
    assert "MatmulOp.execute_device" in emitted
    assert emitted.count("mogg_launch_declarative[") == 1
    assert "_MoggOutputStoreFusionTensor" in emitted

    rng = np.random.default_rng(seed=4)
    b_np = (rng.standard_normal((n, k)) / 16).astype(np.float16)
    bias_np = rng.standard_normal(n).astype(np.float16)
    for m in (1, 5, 37, 8192):
        a_np = rng.standard_normal((m, k)).astype(np.float16)
        residual_np = rng.standard_normal((m, n)).astype(np.float16)
        (out,) = model.execute(
            *(
                Buffer.from_numpy(x).to(d)
                for x, d in zip(
                    (a_np, b_np, bias_np, residual_np),
                    model.input_devices,
                    strict=True,
                )
            )
        )
        out_np = out.to_numpy()
        assert out_np.dtype == out_dtype.to_numpy()
        product_np = a_np.astype(np.float32) @ b_np.astype(np.float32).T
        expected = _gelu_tanh(product_np + bias_np) + residual_np
        np.testing.assert_allclose(
            out_np.astype(np.float32),
            expected,
            rtol=2e-2,
            atol=2e-2,
            err_msg=f"m={m}",
        )
