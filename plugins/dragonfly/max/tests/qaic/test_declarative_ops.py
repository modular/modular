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
"""End-to-end tests of the declarative path on QAIC.

A declarative op has a device-side `execute_device` and a host-side
`execute_configuration` in place of an `execute` that launches the kernel
itself; the graph compiler writes the launch. `qaic` registers ops such as
`mo.top_k` and `mo.composite.reduce.softmax` that way, and these graphs load
its built package as a custom extension.

Each case covers a graph-compiler feature of the declarative path with a
representative op: the graph compiler's launch, graph blobs, and dispatch
between a declarative op and the builtin. Not every op runs here: an op's
shapes, dtypes and numerics belong in its kernel's Mojo tests, which compile no
graph, so adding an op doesn't grow this suite.
"""

import os
import re
from pathlib import Path

import numpy as np
import pytest
from max.driver import Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import DeviceRef, Graph, TensorType, ops

_WORKSPACE_KERNELS = Path(os.environ["MODULAR_QAIC_DECLARATIVE_WORKSPACE_PATH"])
# Turns graph blobs on, with a cap above the size of any blob these graphs form.
_GRAPH_BLOB_MAX_CALLS = "8"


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


# The launch runs only the cores in the execution configuration, one per row
# up to every core, so a shape with fewer rows than cores runs on fewer cores.
@pytest.mark.parametrize("shape, k", [((3, 64), 2), ((64, 256), 4)])
def test_declarative_launch(
    shape: tuple[int, ...],
    k: int,
    tmp_path: Path,
) -> None:
    """The graph compiler launches a declarative op, here `TopKOp`, itself."""
    dev = Accelerator(0)
    rng = np.random.default_rng(seed=1)
    x_np = rng.standard_normal(shape).astype(np.float16)

    dev_ref = DeviceRef.from_device(dev)
    x_type = TensorType(dtype=DType.float16, shape=shape, device=dev_ref)

    with Graph(
        "qaic_declarative_top_k",
        input_types=[x_type],
    ) as graph:
        graph.output(*ops.top_k(graph.inputs[0], k, axis=-1))

    model, emitted = _compile(graph, dev, tmp_path)

    # MAX's built-in `TopK` computes the same values, so only the emitted Mojo
    # shows which kernel ran.
    assert "TopKOp.execute_device" in emitted
    assert "TopKOp.execute_configuration" in emitted
    assert "mogg_launch_declarative" in emitted
    assert not re.search(r"\bTopK\.execute\b", emitted)

    x_buf = Buffer.from_numpy(x_np).to(model.input_devices[0])
    values, indices = model.execute(x_buf)
    values_np = values.to_numpy()
    indices_np = indices.to_numpy()

    expected = -np.sort(-x_np, axis=-1)[..., :k]
    np.testing.assert_array_equal(values_np, expected)
    np.testing.assert_array_equal(
        np.take_along_axis(x_np, indices_np, axis=-1), values_np
    )


def test_declarative_top_k_graph_blob(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two chained ops.top_k launch as one graph blob, on fewer cores than the
    device has."""
    shape, k1, k2 = (3, 64), 8, 3
    dev = Accelerator(0)
    rng = np.random.default_rng(seed=2)
    x_np = rng.standard_normal(shape).astype(np.float16)

    dev_ref = DeviceRef.from_device(dev)
    x_type = TensorType(dtype=DType.float16, shape=shape, device=dev_ref)

    with Graph(
        "qaic_declarative_top_k_graph_blob",
        input_types=[x_type],
    ) as graph:
        top, _ = ops.top_k(graph.inputs[0], k1, axis=-1)
        graph.output(*ops.top_k(top, k2, axis=-1))

    monkeypatch.setenv(
        "MODULAR_MAX_DEBUG_GRAPH_BLOB_MAX_CALLS", _GRAPH_BLOB_MAX_CALLS
    )
    model, emitted = _compile(graph, dev, tmp_path)
    assert emitted.count("TopKOp.execute_device") == 2
    assert emitted.count("mogg_launch_declarative[") == 1
    assert "_graph_blob_barrier()" in emitted

    x_buf = Buffer.from_numpy(x_np).to(model.input_devices[0])
    values, indices = model.execute(x_buf)
    values_np = values.to_numpy()
    indices_np = indices.to_numpy()

    top_np = -np.sort(-x_np, axis=-1)[..., :k1]
    np.testing.assert_array_equal(values_np, top_np[..., :k2])
    np.testing.assert_array_equal(
        np.take_along_axis(top_np, indices_np, axis=-1), values_np
    )


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def _rms_norm(
    x: np.ndarray, gamma: np.ndarray, epsilon: float, weight_offset: float
) -> np.ndarray:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + epsilon)
    return x / rms * (gamma + weight_offset)


def _layer_norm(
    x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, epsilon: float
) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + epsilon) * gamma + beta


_EPSILON = 1e-6
_WEIGHT_OFFSET = 1.0


def test_declarative_graph_blob_chain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """layer_norm, softmax and top_k launch as one graph blob."""
    shape, k = (16, 128), 4
    dev = Accelerator(0)
    rng = np.random.default_rng(seed=5)
    x_np = rng.standard_normal(shape).astype(np.float16)
    gamma_np = rng.standard_normal(shape[-1:]).astype(np.float16)
    beta_np = rng.standard_normal(shape[-1:]).astype(np.float16)
    dev_ref = DeviceRef.from_device(dev)
    with Graph(
        "qaic_declarative_graph_blob_chain",
        input_types=[
            TensorType(dtype=DType.float16, shape=shape, device=dev_ref),
            TensorType(dtype=DType.float16, shape=shape[-1:], device=dev_ref),
            TensorType(dtype=DType.float16, shape=shape[-1:], device=dev_ref),
        ],
    ) as graph:
        x, gamma, beta = graph.inputs
        normed = ops.layer_norm(x, gamma, beta, epsilon=_EPSILON)
        graph.output(*ops.top_k(ops.softmax(normed), k, axis=-1))

    monkeypatch.setenv(
        "MODULAR_MAX_DEBUG_GRAPH_BLOB_MAX_CALLS", _GRAPH_BLOB_MAX_CALLS
    )
    model, emitted = _compile(graph, dev, tmp_path)
    for op in ("LayerNormOp", "SoftmaxOp", "TopKOp"):
        assert f"{op}.execute_device" in emitted
    assert emitted.count("mogg_launch_declarative[") == 1
    assert emitted.count("_graph_blob_barrier()") == 2

    values, indices = model.execute(
        Buffer.from_numpy(x_np).to(model.input_devices[0]),
        Buffer.from_numpy(gamma_np).to(model.input_devices[1]),
        Buffer.from_numpy(beta_np).to(model.input_devices[2]),
    )
    values_np = values.to_numpy().astype(np.float32)
    probs = _softmax(
        _layer_norm(
            x_np.astype(np.float32),
            gamma_np.astype(np.float32),
            beta_np.astype(np.float32),
            _EPSILON,
        )
    )
    np.testing.assert_allclose(
        values_np, -np.sort(-probs, axis=-1)[..., :k], rtol=2e-2, atol=1e-3
    )
    np.testing.assert_allclose(
        np.take_along_axis(probs, indices.to_numpy(), axis=-1),
        values_np,
        rtol=2e-2,
        atol=1e-3,
    )


def test_declarative_gather_keeps_cpu_builtin(tmp_path: Path) -> None:
    """A gather on the CPU runs the builtin, also in a graph that loads
    `GatherOp`, as GPT-2's last-token gather does."""
    dev = Accelerator(0)
    x_np = (
        np.random.default_rng(seed=7)
        .standard_normal((16, 768))
        .astype(np.float16)
    )
    idx_np = np.array([3, 15, 0], np.uint32)
    dev_ref = DeviceRef.from_device(dev)
    with Graph(
        "qaic_declarative_gather_cpu",
        input_types=[
            TensorType(DType.float16, x_np.shape, dev_ref),
            TensorType(DType.uint32, idx_np.shape, dev_ref),
        ],
    ) as graph:
        x, idx = graph.inputs
        graph.output(
            ops.gather(x, idx, axis=0),
            ops.gather(x.to(DeviceRef.CPU()), idx.to(DeviceRef.CPU()), axis=0),
        )

    model, emitted = _compile(graph, dev, tmp_path)
    assert "GatherOp.execute_device" in emitted
    assert re.search(r"\bGather\.execute\b", emitted)

    on_device, on_cpu = model.execute(
        Buffer.from_numpy(x_np).to(model.input_devices[0]),
        Buffer.from_numpy(idx_np).to(model.input_devices[1]),
    )
    expected = np.take(x_np, idx_np, axis=0)
    np.testing.assert_array_equal(on_device.to_numpy(), expected)
    np.testing.assert_array_equal(on_cpu.to_numpy(), expected)


def test_declarative_graph_blob_fewer_cores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ops.rms_norm of an embedding table and ops.gather of its rows launch as
    one graph blob: the norm runs on every core, the gather on 7 of them."""
    vocab, hidden = 1000, 768
    dev = Accelerator(0)
    rng = np.random.default_rng(seed=8)
    table_np = rng.standard_normal((vocab, hidden)).astype(np.float16)
    gamma_np = rng.standard_normal(hidden).astype(np.float16)
    ids_np = np.array([5, 0, 999, -1, 42, 5, 17], np.int64)
    dev_ref = DeviceRef.from_device(dev)
    with Graph(
        "qaic_declarative_gather_graph_blob",
        input_types=[
            TensorType(DType.float16, table_np.shape, dev_ref),
            TensorType(DType.int64, ids_np.shape, dev_ref),
            TensorType(DType.float16, gamma_np.shape, dev_ref),
        ],
    ) as graph:
        table, ids, gamma = graph.inputs
        normed = ops.rms_norm(
            table, gamma, _EPSILON, weight_offset=_WEIGHT_OFFSET
        )
        graph.output(ops.gather(normed, ids, axis=0))

    monkeypatch.setenv(
        "MODULAR_MAX_DEBUG_GRAPH_BLOB_MAX_CALLS", _GRAPH_BLOB_MAX_CALLS
    )
    model, emitted = _compile(graph, dev, tmp_path)
    for op in ("GatherOp", "RmsNormOp"):
        assert f"{op}.execute_device" in emitted
    assert emitted.count("mogg_launch_declarative[") == 1
    assert emitted.count("_graph_blob_barrier()") == 1

    (out,) = model.execute(
        Buffer.from_numpy(table_np).to(model.input_devices[0]),
        Buffer.from_numpy(ids_np).to(model.input_devices[1]),
        Buffer.from_numpy(gamma_np).to(model.input_devices[2]),
    )
    expected = np.take(
        _rms_norm(
            table_np.astype(np.float32),
            gamma_np.astype(np.float32),
            _EPSILON,
            _WEIGHT_OFFSET,
        ),
        ids_np,
        axis=0,
    )
    np.testing.assert_allclose(
        out.to_numpy().astype(np.float32), expected, rtol=2e-2, atol=2e-2
    )


def test_declarative_graph_blob_fan_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """softmax and top_k both read rms_norm's result, in one graph blob."""
    shape, k = (16, 128), 4
    dev = Accelerator(0)
    rng = np.random.default_rng(seed=6)
    x_np = rng.standard_normal(shape).astype(np.float16)
    gamma_np = rng.standard_normal(shape[-1:]).astype(np.float16)
    dev_ref = DeviceRef.from_device(dev)
    with Graph(
        "qaic_declarative_graph_blob_fan_out",
        input_types=[
            TensorType(dtype=DType.float16, shape=shape, device=dev_ref),
            TensorType(dtype=DType.float16, shape=shape[-1:], device=dev_ref),
        ],
    ) as graph:
        x, gamma = graph.inputs
        normed = ops.rms_norm(x, gamma, _EPSILON, weight_offset=_WEIGHT_OFFSET)
        graph.output(ops.softmax(normed), *ops.top_k(normed, k, axis=-1))

    monkeypatch.setenv(
        "MODULAR_MAX_DEBUG_GRAPH_BLOB_MAX_CALLS", _GRAPH_BLOB_MAX_CALLS
    )
    model, emitted = _compile(graph, dev, tmp_path)
    assert emitted.count("mogg_launch_declarative[") == 1

    probs, values, indices = model.execute(
        Buffer.from_numpy(x_np).to(model.input_devices[0]),
        Buffer.from_numpy(gamma_np).to(model.input_devices[1]),
    )
    normed_np = _rms_norm(
        x_np.astype(np.float32),
        gamma_np.astype(np.float32),
        _EPSILON,
        _WEIGHT_OFFSET,
    )
    np.testing.assert_allclose(
        probs.to_numpy().astype(np.float32),
        _softmax(normed_np),
        rtol=2e-2,
        atol=1e-3,
    )
    values_np = values.to_numpy().astype(np.float32)
    np.testing.assert_allclose(
        values_np, -np.sort(-normed_np, axis=-1)[..., :k], rtol=2e-2, atol=2e-2
    )
    np.testing.assert_allclose(
        np.take_along_axis(normed_np, indices.to_numpy(), axis=-1),
        values_np,
        rtol=2e-2,
        atol=2e-2,
    )


def test_declarative_graph_blob_elementwise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """softmax, a bias add and top_k launch as one graph blob. The add is a
    generated elementwise kernel, which runs on every core while softmax and
    top_k run on 7: it broadcasts the bias, and its rows of 1000 aren't a
    multiple of the SIMD width."""
    shape, k = (7, 1000), 4
    dev = Accelerator(0)
    rng = np.random.default_rng(seed=9)
    x_np = rng.standard_normal(shape).astype(np.float16)
    bias_np = rng.standard_normal(shape[-1:]).astype(np.float16)
    dev_ref = DeviceRef.from_device(dev)
    with Graph(
        "qaic_declarative_graph_blob_elementwise",
        input_types=[
            TensorType(dtype=DType.float16, shape=shape, device=dev_ref),
            TensorType(dtype=DType.float16, shape=shape[-1:], device=dev_ref),
        ],
    ) as graph:
        x, bias = graph.inputs
        graph.output(*ops.top_k(ops.softmax(x) + bias, k, axis=-1))

    monkeypatch.setenv(
        "MODULAR_MAX_DEBUG_GRAPH_BLOB_MAX_CALLS", _GRAPH_BLOB_MAX_CALLS
    )
    model, emitted = _compile(graph, dev, tmp_path)
    for op in ("SoftmaxOp", "TopKOp"):
        assert f"{op}.execute_device" in emitted
    assert emitted.count("_graph_blob_foreach[") == 1
    assert emitted.count("mogg_launch_declarative[") == 1
    assert emitted.count("_graph_blob_barrier()") == 2

    values, indices = model.execute(
        Buffer.from_numpy(x_np).to(model.input_devices[0]),
        Buffer.from_numpy(bias_np).to(model.input_devices[1]),
    )
    shifted = _softmax(x_np.astype(np.float32)) + bias_np.astype(np.float32)
    values_np = values.to_numpy().astype(np.float32)
    np.testing.assert_allclose(
        values_np, -np.sort(-shifted, axis=-1)[..., :k], rtol=2e-2, atol=1e-3
    )
    np.testing.assert_allclose(
        np.take_along_axis(shifted, indices.to_numpy(), axis=-1),
        values_np,
        rtol=2e-2,
        atol=1e-3,
    )


@pytest.mark.parametrize("static_m", [True, False])
def test_declarative_matmul_static_m(static_m: bool) -> None:
    """`matmul.declarative` computes `a @ b^T` with a static M, which chooses
    the body at compile time, and with a dynamic M, which chooses it on the
    device. K and N are static in both cases, as a model's weight dims are. A
    static dim that differs from the run-time one fails the kernel's shape
    check."""
    k, n = 768, 2304
    m_dim: int | str = 4 if static_m else "m"
    dev = Accelerator(0)
    dev_ref = DeviceRef.from_device(dev)
    with Graph(
        "qaic_declarative_matmul",
        input_types=[
            TensorType(DType.float16, [m_dim, k], dev_ref),
            TensorType(DType.float16, [n, k], dev_ref),
        ],
        custom_extensions=[_DECLARATIVE_KERNELS],
    ) as graph:
        a, b = graph.inputs
        graph.output(
            ops.custom(
                "matmul.declarative",
                device=dev_ref,
                values=[a, b],
                out_types=[TensorType(DType.float16, [m_dim, n], dev_ref)],
                parameters={"transpose_b": True},
            )[0]
        )

    model = InferenceSession(devices=[dev]).load(graph)

    rng = np.random.default_rng(seed=8)
    b_np = (rng.standard_normal((n, k)) * 0.0625).astype(np.float16)
    b_buf = Buffer.from_numpy(b_np).to(model.input_devices[1])
    for m in [4] if static_m else [1, 4]:
        a_np = rng.standard_normal((m, k)).astype(np.float16)
        (c,) = model.execute(
            Buffer.from_numpy(a_np).to(model.input_devices[0]), b_buf
        )
        np.testing.assert_allclose(
            c.to_numpy().astype(np.float32),
            a_np.astype(np.float32) @ b_np.astype(np.float32).T,
            rtol=2e-2,
            atol=2e-2,
        )


def test_declarative_workspace_buffer(tmp_path: Path) -> None:
    """The graph compiler sizes a declarative kernel's workspace buffer on the
    host and passes the buffer to the device."""
    shape = (4, 32)
    dev = Accelerator(0)
    x_np = np.arange(np.prod(shape), dtype=np.float16).reshape(shape)
    dev_ref = DeviceRef.from_device(dev)
    x_type = TensorType(DType.float16, shape, device=dev_ref)
    with Graph(
        "qaic_declarative_workspace_buffer",
        input_types=[x_type],
        custom_extensions=[_WORKSPACE_KERNELS],
    ) as graph:
        graph.output(
            ops.custom(
                "declarative_copy_through_workspace",
                device=dev_ref,
                values=[graph.inputs[0]],
                out_types=[x_type],
            )[0]
        )

    model, emitted = _compile(graph, dev, tmp_path)
    assert "CopyThroughWorkspace.workspace_size" in emitted
    assert "CopyThroughWorkspace.execute_device" in emitted
    assert emitted.count("mogg_launch_declarative[") == 1

    (out,) = model.execute(Buffer.from_numpy(x_np).to(model.input_devices[0]))
    # The kernel asks for two bytes for each element.
    np.testing.assert_array_equal(out.to_numpy(), x_np + 2 * x_np.size)


def test_declarative_workspace_buffer_graph_blob(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two kernels launch as one graph blob, each with its own workspace
    buffer."""
    shape = (4, 8)
    dev = Accelerator(0)
    x_np = np.arange(np.prod(shape), dtype=np.float16).reshape(shape)
    dev_ref = DeviceRef.from_device(dev)
    x_type = TensorType(DType.float16, shape, device=dev_ref)
    with Graph(
        "qaic_declarative_workspace_buffer_graph_blob",
        input_types=[x_type],
        custom_extensions=[_WORKSPACE_KERNELS],
    ) as graph:
        x = graph.inputs[0]
        for _ in range(2):
            x = ops.custom(
                "declarative_copy_through_workspace",
                device=dev_ref,
                values=[x],
                out_types=[x_type],
            )[0]
        graph.output(x)

    monkeypatch.setenv(
        "MODULAR_MAX_DEBUG_GRAPH_BLOB_MAX_CALLS", _GRAPH_BLOB_MAX_CALLS
    )
    model, emitted = _compile(graph, dev, tmp_path)
    # The two kernels read the same shape, so one size computation is emitted.
    assert "CopyThroughWorkspace.workspace_size" in emitted
    assert emitted.count("CopyThroughWorkspace.execute_device") == 2
    assert emitted.count("mogg_launch_declarative[") == 1
    assert ".barrier()" in emitted

    (out,) = model.execute(Buffer.from_numpy(x_np).to(model.input_devices[0]))
    # Each kernel asks for two bytes for each element.
    np.testing.assert_array_equal(out.to_numpy(), x_np + 4 * x_np.size)


# The shape is one axis of the FLUX.2 RoPE table.
@pytest.mark.parametrize(
    "dtype, np_dtype",
    [(DType.float32, np.float32), (DType.float16, np.float16)],
    ids=["fp32", "fp16"],
)
def test_repeat_interleave_dragonfly(
    dtype: DType, np_dtype: type, tmp_path: Path
) -> None:
    """The dragonfly `repeat_interleave` replaces the builtin, whose kernels for a
    repeat count for each element do not compile for the device."""
    dev = Accelerator(0)
    x_np = (
        np.random.default_rng(seed=11)
        .standard_normal((68, 16))
        .astype(np_dtype)
    )
    dev_ref = DeviceRef.from_device(dev)
    with Graph(
        "qaic_repeat_interleave",
        input_types=[TensorType(dtype, x_np.shape, dev_ref)],
    ) as graph:
        graph.output(ops.repeat_interleave(graph.inputs[0].tensor, 2, axis=1))

    model, emitted = _compile(graph, dev, tmp_path)
    assert "RepeatInterleaveOp.execute" in emitted

    (out,) = model.execute(Buffer.from_numpy(x_np).to(model.input_devices[0]))
    np.testing.assert_array_equal(out.to_numpy(), np.repeat(x_np, 2, axis=1))
