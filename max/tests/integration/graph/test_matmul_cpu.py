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
"""Executes CPU matmul and batched matmul graphs through the graph compiler.

The cases cover the shapes and graph forms that take a distinct lowering on
CPU: symbolic batched operands, degenerate M, N and K, fused epilogues that
read a transposed operand, constant B operands that the compiler packs at
compile time, a computed B read through its transpose, and a rank-2 operand
broadcast to a batched one.

Every graph is built into one `Module` at import and compiled by a single
`load_all`: each compile has a fixed cost that is most of the cost of these
small graphs.
"""

from __future__ import annotations

import numpy as np
import pytest
import run_time_ops
import torch
from fusion_utils import check_fusion, execute
from max._core.dialects import builtin, kgen, mo
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import DeviceRef, Graph, Module, TensorType, TensorValue, ops

_MODULE = Module()
_CPU = DeviceRef.CPU()


def _cpu(dtype: DType, shape: list[int | str]) -> TensorType:
    return TensorType(dtype, shape, device=_CPU)


def _graph(name: str, *inputs: list[int | str] | TensorType) -> Graph:
    """A CPU graph in the shared module; a bare shape means float32."""
    types = [
        i if isinstance(i, TensorType) else _cpu(DType.float32, i)
        for i in inputs
    ]
    return Graph(name, input_types=types, module=_MODULE)


def _random(*shape: int) -> np.ndarray:
    return np.random.default_rng(0).standard_normal(shape).astype(np.float32)


@pytest.fixture(scope="module")
def models(session: InferenceSession) -> dict[str, Model]:
    return session.load_all(_MODULE)


with _graph(
    "batch_matmul_dynamic_rank3", ["b", "m", "k"], ["b", "k", "n"]
) as batch_matmul_dynamic_rank3:
    a, b = (v.tensor for v in batch_matmul_dynamic_rank3.inputs)
    batch_matmul_dynamic_rank3.output(ops.matmul(a, b))

with _graph(
    "batch_matmul_dynamic_rank4",
    ["b", "h", "m", "k"],
    ["b", "h", "k", "n"],
) as batch_matmul_dynamic_rank4:
    a, b = (v.tensor for v in batch_matmul_dynamic_rank4.inputs)
    batch_matmul_dynamic_rank4.output(ops.matmul(a, b))


@pytest.mark.parametrize(
    "graph, lhs_shape, rhs_shape",
    [
        (batch_matmul_dynamic_rank3, (1, 4, 2), (1, 2, 3)),
        (batch_matmul_dynamic_rank3, (2, 5, 3), (2, 3, 7)),
        (batch_matmul_dynamic_rank4, (1, 2, 4, 2), (1, 2, 2, 3)),
    ],
)
def test_batch_matmul_dynamic(
    models: dict[str, Model],
    graph: Graph,
    lhs_shape: tuple[int, ...],
    rhs_shape: tuple[int, ...],
) -> None:
    """A batched matmul with every dimension symbolic runs at the fed shapes."""
    a, b = _random(*lhs_shape), _random(*rhs_shape)
    (out,) = execute(models[graph.name], a, b)
    np.testing.assert_allclose(out, a @ b, rtol=1e-5, atol=1e-5)


with _graph(
    "batch_matmul_small_output_add",
    [3, 1, 3],
    [3, 3, 1],
) as batch_matmul_small_output_add:
    a, b = (v.tensor for v in batch_matmul_small_output_add.inputs)
    batch_matmul_small_output_add.output(ops.matmul(a, b) + 1.0)

with _graph(
    "batch_matmul_outer_output_add",
    [3, 3, 1],
    [3, 1, 3],
) as batch_matmul_outer_output_add:
    a, b = (v.tensor for v in batch_matmul_outer_output_add.inputs)
    batch_matmul_outer_output_add.output(ops.matmul(a, b) + 1.0)

with _graph(
    "batch_matmul_small_output_add_u8_s8",
    _cpu(DType.uint8, [3, 1, 3]),
    _cpu(DType.int8, [3, 3, 1]),
) as batch_matmul_small_output_add_u8_s8:
    a, b = (v.tensor for v in batch_matmul_small_output_add_u8_s8.inputs)
    batch_matmul_small_output_add_u8_s8.output(
        ops.matmul(a, b, out_dtype=DType.int32)
        + ops.constant(1, DType.int32, device=_CPU)
    )

with _graph(
    "batch_matmul_outer_output_add_u8_s8",
    _cpu(DType.uint8, [3, 3, 1]),
    _cpu(DType.int8, [3, 1, 3]),
) as batch_matmul_outer_output_add_u8_s8:
    a, b = (v.tensor for v in batch_matmul_outer_output_add_u8_s8.inputs)
    batch_matmul_outer_output_add_u8_s8.output(
        ops.matmul(a, b, out_dtype=DType.int32)
        + ops.constant(1, DType.int32, device=_CPU)
    )

# A batch of 3x1x3 identity rows and the batch of 3x3x1 columns 1..9: each
# batch picks one element of its column.
_IDENTITY_ROWS = np.eye(3).reshape(3, 1, 3)
_COLUMNS = np.arange(1, 10).reshape(3, 3, 1)


def test_batch_matmul_small_output_fused_add(models: dict[str, Model]) -> None:
    """A batched matmul with M = N = 1 fuses a broadcast add as its epilogue."""
    model = models[batch_matmul_small_output_add.name]
    check_fusion(model, r"mo\.batch_matmul.*mo\.add")
    (out,) = execute(
        model,
        _IDENTITY_ROWS.astype(np.float32),
        _COLUMNS.astype(np.float32),
    )
    np.testing.assert_array_equal(out.reshape(3), [2.0, 6.0, 10.0])


def test_batch_matmul_outer_output_fused_add(models: dict[str, Model]) -> None:
    """A batched outer product (K = 1) fuses a broadcast add as its
    epilogue."""
    model = models[batch_matmul_outer_output_add.name]
    check_fusion(model, r"mo\.batch_matmul.*mo\.add")
    columns = _COLUMNS.astype(np.float32)
    rows = _IDENTITY_ROWS.astype(np.float32)
    (out,) = execute(model, columns, rows)
    np.testing.assert_array_equal(out, columns @ rows + 1.0)


def test_batch_matmul_mixed_integer_fused_add(models: dict[str, Model]) -> None:
    """A uint8 by int8 batched matmul into int32 fuses an int32 add as its
    epilogue, for both an M = N = 1 and a K = 1 shape."""
    small = models[batch_matmul_small_output_add_u8_s8.name]
    check_fusion(small, r"mo\.batch_matmul.*mo\.add")
    (out,) = execute(
        small, _IDENTITY_ROWS.astype(np.uint8), _COLUMNS.astype(np.int8)
    )
    np.testing.assert_array_equal(out.reshape(3), [2, 6, 10])

    outer = models[batch_matmul_outer_output_add_u8_s8.name]
    check_fusion(outer, r"mo\.batch_matmul.*mo\.add")
    (out,) = execute(
        outer, _COLUMNS.astype(np.uint8), _IDENTITY_ROWS.astype(np.int8)
    )
    expected = _COLUMNS.astype(np.int32) @ _IDENTITY_ROWS.astype(np.int32) + 1
    np.testing.assert_array_equal(out, expected)


def _transposed_epilogue_graph(m: int, k: int, n: int) -> Graph:
    with _graph(
        f"matmul_transposed_epilogue_{m}_{k}_{n}", [m, k], [k, n], [n, m]
    ) as graph:
        a, b, c = (v.tensor for v in graph.inputs)
        graph.output(ops.matmul(a, b) * 0.25 + ops.transpose(c, 0, 1))
    return graph


_TRANSPOSED_EPILOGUE_SHAPES = [(5, 4, 4), (2, 4, 40), (64, 4, 2)]
_TRANSPOSED_EPILOGUE_GRAPHS = {
    shape: _transposed_epilogue_graph(*shape)
    for shape in _TRANSPOSED_EPILOGUE_SHAPES
}


@pytest.mark.parametrize("shape", _TRANSPOSED_EPILOGUE_SHAPES)
def test_matmul_epilogue_reads_transposed_operand(
    models: dict[str, Model], shape: tuple[int, int, int]
) -> None:
    """A matmul epilogue scales the result and adds a transposed operand,
    reading that operand in the fused kernel through the transpose."""
    m, k, n = shape
    model = models[_TRANSPOSED_EPILOGUE_GRAPHS[shape].name]
    check_fusion(model, r"mo\.matmul.*mo\.add")
    a = np.ones((m, k), dtype=np.float32)
    b = np.ones((k, n), dtype=np.float32)
    # The lit test's addend: m * n consecutive values centered on zero.
    c = np.arange(-(m * n) / 2, (m * n) / 2, dtype=np.float32).reshape(n, m)
    (out,) = execute(model, a, b, c)
    np.testing.assert_array_equal(out, (a @ b) * 0.25 + c.T)


def _matmul_graph(m: int, k: int, n: int) -> Graph:
    with _graph(f"matmul_{m}_{k}_{n}", [m, k], [k, n]) as graph:
        a, b = (v.tensor for v in graph.inputs)
        graph.output(ops.matmul(a, b))
    return graph


# K = 1 (outer products), N = 1 (a dot product and a matrix-vector product),
# M = 1, and the square and wide shapes beside them.
_DEGENERATE_SHAPES = [
    (5, 1, 3),
    (4, 1, 3),
    (1, 4, 1),
    (64, 4, 1),
    (1, 4, 40),
    (5, 2, 3),
    (3, 3, 3),
]
_DEGENERATE_GRAPHS = {
    shape: _matmul_graph(*shape) for shape in _DEGENERATE_SHAPES
}


@pytest.mark.parametrize("shape", _DEGENERATE_SHAPES)
def test_matmul_degenerate_dims(
    models: dict[str, Model], shape: tuple[int, int, int]
) -> None:
    """A matmul with M, N or K equal to one computes exact products."""
    m, k, n = shape
    a = np.arange(-(m * k) / 2, (m * k) / 2, dtype=np.float32).reshape(m, k)
    b = np.arange(k * n, dtype=np.float32).reshape(k, n)
    (out,) = execute(models[_DEGENERATE_GRAPHS[shape].name], a, b)
    np.testing.assert_array_equal(out, a @ b)


_DENSE_FEATURES = 12
_DENSE_WEIGHT = _random(_DENSE_FEATURES, _DENSE_FEATURES)
_DENSE_BIAS = _random(_DENSE_FEATURES)

with _graph("dense_erf_gelu", ["batch", _DENSE_FEATURES]) as dense_erf_gelu:
    (x,) = (v.tensor for v in dense_erf_gelu.inputs)
    y = ops.matmul(
        x, ops.constant(_DENSE_WEIGHT, DType.float32, device=_CPU)
    ) + ops.constant(_DENSE_BIAS, DType.float32, device=_CPU)
    gelu = y * 0.5 * (1.0 + ops.erf(y * 0.70710677))
    dense_erf_gelu.output(gelu * 0.5 + 0.25)


@pytest.mark.parametrize("batch", [10, 11])
def test_dense_erf_gelu(models: dict[str, Model], batch: int) -> None:
    """A dense layer with a constant weight and an erf GELU tail runs at two
    batch sizes."""
    x = np.random.default_rng(batch).standard_normal(
        (batch, _DENSE_FEATURES), dtype=np.float32
    )
    (out,) = execute(models[dense_erf_gelu.name], x)
    y = torch.from_numpy(x @ _DENSE_WEIGHT + _DENSE_BIAS)
    expected = y * 0.5 * (1.0 + torch.erf(y * 0.70710677)) * 0.5 + 0.25
    np.testing.assert_allclose(out, expected.numpy(), rtol=1e-5, atol=1e-5)


with _graph("matmul_packb_static_m", [2, 2]) as matmul_packb_static_m:
    (x,) = (v.tensor for v in matmul_packb_static_m.inputs)
    rows = ops.broadcast_to(x, [2000, 2, 2]).reshape([4000, 2])
    matmul_packb_static_m.output(
        ops.matmul(
            rows,
            ops.constant(
                np.ones((2, 2), np.float32), DType.float32, device=_CPU
            ),
        )
    )


def test_matmul_constant_b_static_m(models: dict[str, Model]) -> None:
    """A matmul with a constant B and a static M of 4000 packs B at compile
    time."""
    x = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    (out,) = execute(models[matmul_packb_static_m.name], x)
    expected = np.tile(x.sum(axis=1, keepdims=True), (2000, 2))
    np.testing.assert_array_equal(out, expected)


# A [1, 3, 2, 1] constant whose transpose and reshape give the [2, 3] matrix
# [[1, 3, 5], [2, 4, 6]].
_PACK_RESHAPED_WEIGHT = np.arange(1, 7, dtype=np.float32).reshape(1, 3, 2, 1)

with _graph("matmul_packb_transpose_reshape", ["n", 2]) as matmul_packb_reshape:
    (x,) = (v.tensor for v in matmul_packb_reshape.inputs)
    weight = ops.constant(_PACK_RESHAPED_WEIGHT, DType.float32, device=_CPU)
    matmul_packb_reshape.output(
        ops.matmul(x, ops.transpose(weight, 1, 2).reshape([2, 3]))
    )


def test_matmul_constant_b_through_transpose_reshape(
    models: dict[str, Model],
) -> None:
    """A constant B reached through a transpose and a reshape is packed and
    multiplies correctly."""
    (out,) = execute(
        models[matmul_packb_reshape.name], np.ones((2, 2), dtype=np.float32)
    )
    np.testing.assert_array_equal(out, [[3.0, 7.0, 11.0], [3.0, 7.0, 11.0]])


with _graph(
    "matmul_computed_transposed_b", [4, 8], [3, 8]
) as matmul_computed_b:
    x, w = (v.tensor for v in matmul_computed_b.inputs)
    matmul_computed_b.output(ops.matmul(x, ops.transpose(w * w, 0, 1)))


def test_matmul_computed_b_through_transpose(models: dict[str, Model]) -> None:
    """A matmul reads a B that the graph computes through its transpose, with
    no transpose kernel."""
    model = models[matmul_computed_b.name]
    assert not any("mo.transpose" in s for s in model.kernel_summaries), (
        model.kernel_summaries
    )
    x = np.random.default_rng(1).standard_normal((4, 8), dtype=np.float32)
    w = np.random.default_rng(2).standard_normal((3, 8), dtype=np.float32)
    (out,) = execute(model, x, w)
    np.testing.assert_allclose(out, x @ (w * w).T, rtol=1e-5, atol=1e-5)


with _graph("batch_matmul_broadcast_rhs", [4, 3, 2], [2, 3]) as bmm_broadcast:
    x, w = (v.tensor for v in bmm_broadcast.inputs)
    bmm_broadcast.output(
        ops.matmul(x, ops.broadcast_to(w, [4, 2, 3])), ops.matmul(x, w)
    )


def test_batch_matmul_broadcast_rhs(models: dict[str, Model]) -> None:
    """A rank-3 operand times a rank-2 operand, broadcast explicitly and
    implicitly, matches numpy."""
    x, w = _random(4, 3, 2), _random(2, 3)
    explicit, implicit = execute(models[bmm_broadcast.name], x, w)
    np.testing.assert_allclose(explicit, x @ w, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(implicit, x @ w, rtol=1e-5, atol=1e-5)


with _graph("batch_matmul_2x2x2", [2, 2, 2], [2, 2, 2]) as batch_matmul_2x2x2:
    a, b = (v.tensor for v in batch_matmul_2x2x2.inputs)
    batch_matmul_2x2x2.output(ops.matmul(a, b))


def test_batch_matmul_float32(models: dict[str, Model]) -> None:
    """A float32 batched matmul runs as a CPU batched matmul kernel."""
    model = models[batch_matmul_2x2x2.name]
    check_fusion(model, r"mo\.batch_matmul")
    a = np.arange(1, 9, dtype=np.float32).reshape(2, 2, 2)
    (out,) = execute(model, a, a)
    np.testing.assert_array_equal(
        out.reshape(8), [7.0, 10.0, 15.0, 22.0, 67.0, 78.0, 91.0, 106.0]
    )


def _broadcast_batch_matmul(a: TensorValue, b: TensorValue) -> TensorValue:
    """Multiplies rank-3 operands with unrelated symbolic dims, broadcasting
    their batch dims to a shape computed at run time, as a TensorFlow import
    does. `ops.matmul` rejects operands whose dims it can't match, so the
    graph builds `mo.batch_matmul` directly.
    """
    shape_a, shape_b = run_time_ops.shape_of(a), run_time_ops.shape_of(b)
    batch = run_time_ops.broadcast_shape(shape_a[0:1], shape_b[0:1])
    a = ops.broadcast_to(
        a, ops.concat([batch, shape_a[1:3]]), out_dims=["a0", "a1", "a2"]
    )
    b = ops.broadcast_to(
        b, ops.concat([batch, shape_b[1:3]]), out_dims=["b0", "b1", "b2"]
    )
    return Graph.current._add_op_generated(
        mo.BatchMatmulOp,
        result=_cpu(DType.float32, ["o0", "o1", "o2"]),
        input_a=a,
        input_b=b,
        transpose_b=builtin.BoolAttr(False),
        output_param_decls=kgen.ParamDeclArrayAttr([]),
    )[0].tensor


def _run_time_relu(x: TensorValue) -> TensorValue:
    """Takes the max with zero, broadcast to `x` by a shape computed at run
    time."""
    zero = ops.constant(0.0, DType.float32, device=_CPU)
    shape = run_time_ops.broadcast_shape(
        run_time_ops.shape_of(x), run_time_ops.shape_of(zero)
    )
    return ops.max(
        ops.broadcast_to(x, shape, out_dims=x.shape),
        ops.broadcast_to(zero, shape, out_dims=x.shape),
    )


_BROADCAST_BATCH_LHS = _cpu(DType.float32, ["m0", "m1", "m2"])
_BROADCAST_BATCH_RHS = _cpu(DType.float32, ["n0", "n1", "n2"])

with _graph(
    "broadcast_batch_matmul", _BROADCAST_BATCH_LHS, _BROADCAST_BATCH_RHS
) as broadcast_batch_matmul:
    a, b = (v.tensor for v in broadcast_batch_matmul.inputs)
    broadcast_batch_matmul.output(_broadcast_batch_matmul(a, b))

with _graph(
    "broadcast_batch_matmul_relu", _BROADCAST_BATCH_LHS, _BROADCAST_BATCH_RHS
) as broadcast_batch_matmul_relu:
    a, b = (v.tensor for v in broadcast_batch_matmul_relu.inputs)
    broadcast_batch_matmul_relu.output(
        _run_time_relu(_broadcast_batch_matmul(a, b))
    )

with _graph(
    "broadcast_batch_matmul_transposed_rhs",
    _BROADCAST_BATCH_LHS,
    _BROADCAST_BATCH_RHS,
) as broadcast_batch_matmul_transposed_rhs:
    a, b = (v.tensor for v in broadcast_batch_matmul_transposed_rhs.inputs)
    broadcast_batch_matmul_transposed_rhs.output(
        _broadcast_batch_matmul(a, ops.transpose(b, 1, 2))
    )


def _uniform(*shape: int) -> np.ndarray:
    return np.random.default_rng(0).uniform(-2.0, 2.0, shape).astype(np.float32)


def test_broadcast_batch_matmul(models: dict[str, Model]) -> None:
    """A batched matmul over symbolic dims broadcasts a batch of one to the
    other operand's batch at run time."""
    a, b = _uniform(5, 11, 6), _uniform(1, 6, 23)
    (out,) = execute(models[broadcast_batch_matmul.name], a, b)
    np.testing.assert_allclose(out, a @ b, rtol=1e-5, atol=1e-5)


def test_broadcast_batch_matmul_relu(models: dict[str, Model]) -> None:
    """A batched matmul over symbolic dims fuses a run-time broadcast max with
    zero as its epilogue."""
    model = models[broadcast_batch_matmul_relu.name]
    # The compiler rewrites a max with zero to `mo.relu`.
    check_fusion(model, r"mo\.batch_matmul.*mo\.relu")
    a, b = _uniform(5, 11, 6), _uniform(1, 6, 23)
    (out,) = execute(model, a, b)
    np.testing.assert_allclose(out, np.maximum(a @ b, 0), rtol=1e-5, atol=1e-5)


def test_broadcast_batch_matmul_transposed_rhs(
    models: dict[str, Model],
) -> None:
    """A batched matmul over symbolic dims reads its right operand through a
    transpose of the last two dims."""
    a, b = _uniform(5, 11, 6), _uniform(1, 23, 6)
    (out,) = execute(models[broadcast_batch_matmul_transposed_rhs.name], a, b)
    np.testing.assert_allclose(
        out, a @ b.transpose(0, 2, 1), rtol=1e-5, atol=1e-5
    )
