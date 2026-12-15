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

"""End-to-end tests for CPU buffers read and written in place.

Each graph orders its buffer loads and stores through the buffer's chain, and
the graph compiler fuses them into the kernels around them. These graphs check
the buffer contents after the orderings that fusion must keep: a load feeding
a reduction, two load/compute/store sequences, a store without a reload, a
loaded value used after a later store, strided and offset slice stores with
static, symbolic and run-time bounds, stores inside `cond` and `while_loop`
bodies, and a matmul whose epilogue stores into the buffer.

Every graph is built into one `Module` at import and compiled by a single
`load_all`, since each compile has a fixed cost that dominates these small
graphs.
"""

from __future__ import annotations

import numpy as np
import pytest
from fusion_utils import check_fusion
from max.driver import Buffer
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import (
    BufferType,
    DeviceRef,
    Graph,
    Module,
    TensorType,
    TensorValue,
    ops,
)

_MODULE = Module()
_CPU = DeviceRef.CPU()


def _buffer(shape: list[int | str], dtype: DType = DType.float32) -> BufferType:
    return BufferType(dtype, shape, device=_CPU)


def _tensor(shape: list[int | str], dtype: DType = DType.float32) -> TensorType:
    return TensorType(dtype, shape, device=_CPU)


def _graph(name: str, *types: BufferType | TensorType) -> Graph:
    return Graph(name, input_types=list(types), module=_MODULE)


def _run(
    model: Model, *inputs: np.ndarray | bool
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Executes ``model`` and returns its inputs after execution, then its
    outputs, so a test reads what the graph stored into its buffers."""
    buffers = [
        x if isinstance(x, bool) else Buffer.from_numpy(x.copy())
        for x in inputs
    ]
    outputs = model.execute(*buffers)
    after = [b.to_numpy() for b in buffers if isinstance(b, Buffer)]
    return after, [o.to_numpy() for o in outputs]


@pytest.fixture(scope="module")
def models(session: InferenceSession) -> dict[str, Model]:
    return session.load_all(_MODULE)


with _graph("load_add_mean", _buffer([2, 3]), _tensor([2, 3])) as load_add_mean:
    buf = load_add_mean.inputs[0].buffer
    t = load_add_mean.inputs[1].tensor
    load_add_mean.output(ops.mean(ops.buffer_load(buf) + t, axis=0))


def test_load_feeds_reduction(models: dict[str, Model]) -> None:
    """Checks a buffer load that feeds a reduction through an elementwise op
    fuses into the reduction kernel, and leaves the buffer unchanged."""
    model = models[load_add_mean.name]
    check_fusion(model, r"mo\.mutable\.load.*mo\.add.*mo\.reduce\.add")
    rng = np.random.default_rng(0)
    b = rng.standard_normal((2, 3)).astype(np.float32)
    t = rng.standard_normal((2, 3)).astype(np.float32)
    (b_after, _), (out,) = _run(model, b, t)
    np.testing.assert_allclose(out, np.mean(b + t, axis=0, keepdims=True))
    np.testing.assert_array_equal(b_after, b)


with _graph(
    "sequenced_adds", _buffer([2, 2]), _tensor([2, 2])
) as sequenced_adds:
    buf = sequenced_adds.inputs[0].buffer
    rhs = sequenced_adds.inputs[1].tensor
    buf[...] = buf[...] + rhs
    buf[...] = buf[...] + rhs
    sequenced_adds.output()

with _graph("add_relu", _buffer([2, 2])) as add_relu:
    buf = add_relu.inputs[0].buffer
    buf[...] = buf[...] + ops.constant(
        np.array([[2.0, -2.0], [3.0, -4.0]], dtype=np.float32),
        DType.float32,
        _CPU,
    )
    buf[...] = ops.relu(buf[...])
    add_relu.output()


def test_two_load_compute_store_sequences(models: dict[str, Model]) -> None:
    """Checks that a second load reads what the first store wrote."""
    ones = np.ones((2, 2), dtype=np.float32)
    (b_after, _), _ = _run(models[sequenced_adds.name], ones, ones)
    np.testing.assert_array_equal(b_after, np.full((2, 2), 3.0))

    (b_after,), _ = _run(models[add_relu.name], ones)
    np.testing.assert_array_equal(b_after, [[3.0, 0.0], [4.0, 0.0]])


with _graph("store_twice", _buffer([2, 2]), _tensor([2, 2])) as store_twice:
    buf = store_twice.inputs[0].buffer
    rhs = store_twice.inputs[1].tensor
    r = ops.buffer_load(buf) + rhs
    ops.buffer_store(buf, r)
    ops.buffer_store(buf, -r)
    store_twice.output()


def test_store_after_store_without_reload(models: dict[str, Model]) -> None:
    """Checks that the second of two stores to a buffer, with no load between
    them, wins."""
    ones = np.ones((2, 2), dtype=np.float32)
    (b_after, _), _ = _run(models[store_twice.name], ones, ones)
    np.testing.assert_array_equal(b_after, np.full((2, 2), -2.0))


with _graph(
    "load_used_after_store", _buffer([2, 2]), _tensor([2, 2])
) as load_used_after_store:
    buf = load_used_after_store.inputs[0].buffer
    rhs = load_used_after_store.inputs[1].tensor
    first = ops.buffer_load(buf)
    ops.buffer_store(buf, first + rhs)
    buf[...] = buf[...] + rhs
    load_used_after_store.output(-first)


def test_load_used_after_later_store(models: dict[str, Model]) -> None:
    """Checks that a loaded value read after two later stores still holds the
    buffer's contents from before them."""
    ones = np.ones((2, 2), dtype=np.float32)
    (b_after, _), (out,) = _run(models[load_used_after_store.name], ones, ones)
    np.testing.assert_array_equal(b_after, np.full((2, 2), 3.0))
    np.testing.assert_array_equal(out, np.full((2, 2), -1.0))


with _graph("interior_store", _buffer([5, 5])) as interior_store:
    buf = interior_store.inputs[0].buffer
    zeros = ops.constant(
        np.zeros((3, 3), dtype=np.float32), DType.float32, _CPU
    )
    ops.buffer_store_slice(buf, zeros, [slice(1, 4), slice(1, 4)])
    interior_store.output()


def test_store_slice_at_offset(models: dict[str, Model]) -> None:
    """Checks a slice store that starts past the buffer's first element."""
    (b_after,), _ = _run(
        models[interior_store.name], np.ones((5, 5), dtype=np.float32)
    )
    expected = np.ones((5, 5), dtype=np.float32)
    expected[1:4, 1:4] = 0
    np.testing.assert_array_equal(b_after, expected)


_STRIDED_EXPECTED = np.array(
    [[-2, 1, -2, 1], [1, 1, 1, 1], [-2, 1, -2, 1], [1, 1, 1, 1]],
    dtype=np.float32,
)

with _graph(
    "strided_compute_static", _buffer([4, 4]), _tensor([2, 2])
) as strided_compute_static:
    buf = strided_compute_static.inputs[0].buffer
    t = strided_compute_static.inputs[1].tensor
    window = (slice(0, 4, 2), slice(0, 4, 2))
    buf[window] = -(ops.buffer_load(buf)[window] + t)
    strided_compute_static.output()

with _graph(
    "strided_compute_symbolic", _buffer(["d0", "d1"]), _tensor(["d2", "d3"])
) as strided_compute_symbolic:
    buf = strided_compute_symbolic.inputs[0].buffer
    t = strided_compute_symbolic.inputs[1].tensor
    symbolic_window = [(slice(0, 4, 2), "d2"), (slice(0, 4, 2), "d3")]
    x = ops.buffer_load(buf)[symbolic_window]
    ops.buffer_store_slice(buf, -(x + t), symbolic_window)
    strided_compute_symbolic.output()


@pytest.mark.parametrize(
    "graph",
    [strided_compute_static, strided_compute_symbolic],
    ids=["static", "symbolic"],
)
def test_strided_load_compute_store_slice(
    models: dict[str, Model], graph: Graph
) -> None:
    """Checks a step-2 slice load, compute and step-2 slice store back into
    the same buffer, with static and with symbolic buffer dims."""
    (b_after, _), _ = _run(
        models[graph.name],
        np.ones((4, 4), dtype=np.float32),
        np.ones((2, 2), dtype=np.float32),
    )
    np.testing.assert_array_equal(b_after, _STRIDED_EXPECTED)


with _graph(
    "symbolic_store_reload_store_slice",
    _buffer(["D0", "D1"]),
    _tensor(["D2", "D3"]),
    _tensor(["D4", "D5"]),
) as symbolic_store_reload_store_slice:
    buf = symbolic_store_reload_store_slice.inputs[0].buffer
    x, s = (v.tensor for v in symbolic_store_reload_store_slice.inputs[1:])
    loaded = ops.buffer_load(buf)
    ops.buffer_store(buf, loaded + (x * 1).rebind(loaded.shape))
    reloaded = ops.buffer_load(buf)
    ops.buffer_store_slice(
        buf, s, [(slice(0, 4, 2), "D4"), (slice(0, 4, 2), "D5")]
    )
    symbolic_store_reload_store_slice.output(reloaded)


def test_symbolic_buffer_store_reload_then_store_slice(
    models: dict[str, Model],
) -> None:
    """Checks a buffer of symbolic dims stored, reloaded, then partly
    overwritten by a step-2 slice store after the reload."""
    ones4 = np.ones((4, 4), dtype=np.float32)
    (b_after, _, _), (out,) = _run(
        models[symbolic_store_reload_store_slice.name],
        ones4,
        ones4,
        np.ones((2, 2), dtype=np.float32),
    )
    expected = np.full((4, 4), 2.0, dtype=np.float32)
    expected[::2, ::2] = 1
    np.testing.assert_array_equal(b_after, expected)
    np.testing.assert_array_equal(out, np.full((4, 4), 2.0))


with _graph(
    "negate_then_runtime_step_store",
    _buffer([5, 5]),
    _tensor(["d0", "d1"]),
    _tensor([2], DType.int64),
) as negate_then_runtime_step_store:
    buf = negate_then_runtime_step_store.inputs[0].buffer
    value, steps = (v.tensor for v in negate_then_runtime_step_store.inputs[1:])
    doubled = steps + steps
    buf[...] = -buf[...]
    ops.buffer_store_slice(
        buf,
        value,
        [(slice(0, 5, doubled[0]), "d0"), (slice(0, 5, doubled[1]), "d1")],
    )
    negate_then_runtime_step_store.output()

with _graph(
    "negate_then_constant_step_store", _buffer([5, 5]), _tensor([3, 3])
) as negate_then_constant_step_store:
    buf = negate_then_constant_step_store.inputs[0].buffer
    value = negate_then_constant_step_store.inputs[1].tensor
    buf[...] = -buf[...]
    buf[::2, ::2] = value
    negate_then_constant_step_store.output()


def _negated_with_strided_ones() -> np.ndarray:
    expected = np.full((5, 5), -1.0, dtype=np.float32)
    expected[::2, ::2] = 1
    return expected


def test_store_slice_with_runtime_step(models: dict[str, Model]) -> None:
    """Checks a slice store whose step is computed at run time, after a
    whole-buffer store."""
    ones = np.ones((5, 5), dtype=np.float32)
    (b_after, _, _), _ = _run(
        models[negate_then_runtime_step_store.name],
        ones,
        np.ones((3, 3), dtype=np.float32),
        np.array([1, 1], dtype=np.int64),
    )
    np.testing.assert_array_equal(b_after, _negated_with_strided_ones())


def test_store_slice_with_constant_step(models: dict[str, Model]) -> None:
    """Checks a step-2 slice store after a whole-buffer store."""
    (b_after, _), _ = _run(
        models[negate_then_constant_step_store.name],
        np.ones((5, 5), dtype=np.float32),
        np.ones((3, 3), dtype=np.float32),
    )
    np.testing.assert_array_equal(b_after, _negated_with_strided_ones())


with _graph(
    "store_in_cond", _buffer([2, 2]), _tensor([], DType.bool)
) as store_in_cond:
    buf = store_in_cond.inputs[0].buffer
    pred = store_in_cond.inputs[1].tensor
    loaded = ops.buffer_load(buf)

    def _then() -> None:
        ops.buffer_store(buf, loaded + loaded)

    def _else() -> None:
        ops.buffer_store(buf, -loaded)

    ops.cond(pred, None, _then, _else)
    store_in_cond.output()


@pytest.mark.parametrize("taken", [True, False])
def test_store_in_cond_branch(models: dict[str, Model], taken: bool) -> None:
    """Checks that only the taken branch of a `cond` stores to the buffer,
    from a value loaded before the `cond`."""
    (b_after,), _ = _run(
        models[store_in_cond.name], np.ones((2, 2), dtype=np.float32), taken
    )
    np.testing.assert_array_equal(
        b_after, np.full((2, 2), 2.0 if taken else -1.0)
    )


with _graph("store_in_while", _buffer([2, 2])) as store_in_while:
    buf = store_in_while.inputs[0].buffer

    def _mean_below_four(x: TensorValue) -> TensorValue:
        return ops.mean(x, axis=0).reshape([]) < 4

    def _double_buffer(x: TensorValue) -> TensorValue:
        buf[...] = buf[...] + buf[...]
        return x + x

    ops.while_loop(
        ops.constant(np.ones(2, dtype=np.float32), DType.float32, _CPU),
        _mean_below_four,
        _double_buffer,
    )
    buf[...] = buf[...] + buf[...]
    store_in_while.output()


def test_store_in_while_body(models: dict[str, Model]) -> None:
    """Checks that each iteration of a `while_loop` body stores to the buffer
    and that a store after the loop reads the last iteration's value."""
    (b_after,), _ = _run(
        models[store_in_while.name], np.ones((2, 2), dtype=np.float32)
    )
    # The body runs for x = 1 and x = 2; the store after the loop is third.
    np.testing.assert_array_equal(b_after, np.full((2, 2), 8.0))


with _graph(
    "load_matmul_add_store", _buffer([4, 4]), _tensor([4, 4]), _tensor([4, 4])
) as load_matmul_add_store:
    buf = load_matmul_add_store.inputs[0].buffer
    w, z = (v.tensor for v in load_matmul_add_store.inputs[1:])
    ops.buffer_store(buf, ops.buffer_load(buf) @ w + z)
    load_matmul_add_store.output()

with _graph(
    "load_matmul_store_twice",
    _buffer([4, 4]),
    _tensor([4, 4]),
    _tensor([4, 4]),
) as load_matmul_store_twice:
    buf = load_matmul_store_twice.inputs[0].buffer
    w1, w2 = (v.tensor for v in load_matmul_store_twice.inputs[1:])
    ops.buffer_store(buf, ops.buffer_load(buf) @ w1)
    ops.buffer_store(buf, ops.buffer_load(buf) @ w2)
    load_matmul_store_twice.output()

with _graph(
    "matmul_cast_add_store",
    _buffer([4, 4], DType.int32),
    _tensor([4, 4], DType.float32),
    _tensor([4, 4], DType.int32),
) as matmul_cast_add_store:
    buf = matmul_cast_add_store.inputs[0].buffer
    a, b = (v.tensor for v in matmul_cast_add_store.inputs[1:])
    ops.buffer_store(buf, (a @ a).cast(DType.int32) + b)
    matmul_cast_add_store.output()


def test_matmul_epilogue_stores_to_loaded_buffer(
    models: dict[str, Model],
) -> None:
    """Checks a matmul that reads a buffer and whose epilogue stores back
    into it, once and in two sequences."""
    ones = np.ones((4, 4), dtype=np.float32)
    (b_after, _, _), _ = _run(
        models[load_matmul_add_store.name], ones, ones, ones
    )
    np.testing.assert_array_equal(b_after, np.full((4, 4), 5.0))

    (b_after, _, _), _ = _run(
        models[load_matmul_store_twice.name], ones, ones, ones
    )
    np.testing.assert_array_equal(b_after, np.full((4, 4), 16.0))


def test_matmul_dtype_changing_epilogue_stores(
    models: dict[str, Model],
) -> None:
    """Checks a float32 matmul whose epilogue casts to int32 and stores into
    an int32 buffer."""
    (b_after, _, _), _ = _run(
        models[matmul_cast_add_store.name],
        np.zeros((4, 4), dtype=np.int32),
        np.ones((4, 4), dtype=np.float32),
        np.ones((4, 4), dtype=np.int32),
    )
    np.testing.assert_array_equal(b_after, np.full((4, 4), 5))
