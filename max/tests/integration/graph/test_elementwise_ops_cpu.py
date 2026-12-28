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

"""Runs elementwise ops on the CPU and checks their values.

Each graph lowers a few elementwise ops through the graph compiler, either over
a symbolic dimension or a static shape, and checks the result against numpy
or against the exact values the op must produce. The inputs are graph inputs,
not constants, so the kernels run instead of being constant folded.

Every graph is built into one `Module` at import and compiled by a single
`load_all`, because each compile has a large fixed cost.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pytest
import run_time_ops
from fusion_utils import execute
from max._core.dialects import mo
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import DeviceRef, Graph, Module, TensorType, TensorValue, ops

_MODULE = Module()
_CPU = DeviceRef.CPU()


def _cpu(dtype: DType, shape: list[int | str]) -> TensorType:
    return TensorType(dtype, shape, device=_CPU)


def _graph(name: str, *inputs: TensorType) -> Graph:
    return Graph(name, input_types=inputs, module=_MODULE)


@pytest.fixture(scope="module")
def models(session: InferenceSession) -> dict[str, Model]:
    return session.load_all(_MODULE)


_F32_N = _cpu(DType.float32, ["n"])
_BOOL_N = _cpu(DType.bool, ["n"])

with _graph("sigmoid", _F32_N) as sigmoid:
    sigmoid.output(ops.sigmoid(sigmoid.inputs[0].tensor))


def test_sigmoid(models: dict[str, Model]) -> None:
    """Computes `ops.sigmoid` over a symbolic dimension."""
    x = np.array([-3.0, -1.0, 0.0, 1.0, 3.0], dtype=np.float32)
    (out,) = execute(models[sigmoid.name], x)
    np.testing.assert_allclose(out, 1 / (1 + np.exp(-x)), rtol=1e-6)
    np.testing.assert_allclose(out[3], 0.7310586, rtol=1e-6)


with _graph("log_and_cos", _F32_N) as log_and_cos:
    (x,) = (v.tensor for v in log_and_cos.inputs)
    log_and_cos.output(ops.log(x), ops.cos(x))


def test_log_and_cos(models: dict[str, Model]) -> None:
    """Computes `ops.log` and `ops.cos` over a symbolic dimension."""
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
    log, cos = execute(models[log_and_cos.name], x)
    np.testing.assert_allclose(log, np.log(x), rtol=1e-6)
    np.testing.assert_allclose(cos, np.cos(x), rtol=1e-5, atol=1e-6)

    x = np.array([0.0, 1.570796, 1.0, -1.0], dtype=np.float32)
    _, cos = execute(models[log_and_cos.name], x)
    np.testing.assert_allclose(
        cos, [1.0, 3.1391e-07, 0.5403023, 0.5403023], rtol=1e-5, atol=1e-6
    )


with _graph("sqrt", _cpu(DType.float32, [6])) as sqrt:
    sqrt.output(ops.sqrt(sqrt.inputs[0].tensor))


def test_sqrt(models: dict[str, Model]) -> None:
    """Computes `ops.sqrt` over a static shape."""
    x = np.array([0.5, 1.0, 2.2, 3.0, 7.9, 10.0], dtype=np.float32)
    (out,) = execute(models[sqrt.name], x)
    np.testing.assert_allclose(out, np.sqrt(x), rtol=1e-6)


with _graph("erf", _cpu(DType.float32, [6])) as erf:
    erf.output(ops.erf(erf.inputs[0].tensor))


def test_erf(models: dict[str, Model]) -> None:
    """Computes `ops.erf`, saturating at -1 and 1 for large inputs."""
    x = np.array([-10.0, -1.0, -0.5, 0.5, 1.0, 10.0], dtype=np.float32)
    (out,) = execute(models[erf.name], x)
    expected = [math.erf(v) for v in x]
    np.testing.assert_allclose(out, expected, rtol=1e-6, atol=1e-6)


with _graph("rounding", _cpu(DType.float32, [8])) as rounding:
    (x,) = (v.tensor for v in rounding.inputs)
    rounding.output(ops.ceil(x), ops.trunc(x), ops.round(x))


def test_rounding(models: dict[str, Model]) -> None:
    """Computes `ops.ceil`, `ops.trunc` and `ops.round`.

    `ops.round` rounds halves to the nearest even integer, like `np.round`.
    """
    x = np.array([-3.5, -3.1, -2.5, -2.1, 2.1, 2.5, 3.1, 3.5], dtype=np.float32)
    ceil, trunc, round_ = execute(models[rounding.name], x)
    np.testing.assert_array_equal(ceil, np.ceil(x))
    np.testing.assert_array_equal(trunc, np.trunc(x))
    np.testing.assert_array_equal(
        round_, [-4.0, -3.0, -2.0, -2.0, 2.0, 2.0, 3.0, 4.0]
    )


with _graph(
    "pow_float", _cpu(DType.float32, [6]), _cpu(DType.float32, [6])
) as pow_float:
    base, exponent = (v.tensor for v in pow_float.inputs)
    pow_float.output(ops.pow(base, exponent))

# `ops.pow` casts both operands to one dtype, so only a direct `mo.pow` reaches
# the integer-exponent kernel.
with _graph(
    "pow_int_exponent", _cpu(DType.float32, [6]), _cpu(DType.int32, [6])
) as pow_int_exponent:
    base, exponent = (v.tensor for v in pow_int_exponent.inputs)
    pow_int_exponent.output(
        Graph.current._add_op_generated(
            mo.PowOp, _cpu(DType.float32, [6]), base, exponent
        )[0].tensor
    )


with _graph(
    "pow_scalar_exponent",
    _cpu(DType.float32, [3, 6]),
    _cpu(DType.int32, [3, 6]),
) as pow_scalar_exponent:
    x, y = (v.tensor for v in pow_scalar_exponent.inputs)
    pow_scalar_exponent.output(
        x ** ops.constant(2.5, DType.float32, device=_CPU),
        ops.pow(y, ops.constant(2, DType.int32, device=_CPU)),
    )


def test_pow(models: dict[str, Model]) -> None:
    """Computes `pow` with float and int32 exponents on negative bases."""
    base = np.array([1.0, -1.0, 2.0, -2.0, 4.0, -4.0], dtype=np.float32)

    exponent = np.array([1.0, 2.0, 3.0, -1.0, -2.0, -3.0], dtype=np.float32)
    (out,) = execute(models[pow_float.name], base, exponent)
    np.testing.assert_allclose(
        out, [1.0, 1.0, 8.0, -0.5, 0.0625, -0.015625], rtol=1e-6
    )

    exponent_int = np.array([1, 2, 3, 4, 5, 6], dtype=np.int32)
    (out,) = execute(models[pow_int_exponent.name], base, exponent_int)
    np.testing.assert_allclose(
        out, [1.0, 1.0, 8.0, 16.0, 1024.0, 4096.0], rtol=1e-6
    )


def test_pow_scalar_exponent(models: dict[str, Model]) -> None:
    """Raises float32 and int32 tensors to a broadcast scalar exponent."""
    x = np.full((3, 6), 50.0, dtype=np.float32)
    y = np.full((3, 6), 3, dtype=np.int32)
    float_out, int_out = execute(models[pow_scalar_exponent.name], x, y)
    np.testing.assert_allclose(float_out, np.full((3, 6), 50.0**2.5), rtol=1e-6)
    np.testing.assert_array_equal(int_out, np.full((3, 6), 9))


with _graph(
    "mod_int", _cpu(DType.int32, ["n"]), _cpu(DType.int32, ["n"])
) as mod_int:
    lhs, rhs = (v.tensor for v in mod_int.inputs)
    mod_int.output(ops.mod(lhs, rhs))

with _graph(
    "mod_float", _cpu(DType.float32, [5]), _cpu(DType.float32, [5])
) as mod_float:
    lhs, rhs = (v.tensor for v in mod_float.inputs)
    mod_float.output(ops.mod(lhs, rhs))


def test_mod(models: dict[str, Model]) -> None:
    """Computes `ops.mod` with the sign of the divisor, like Python's `%`."""
    lhs = np.array([-1, 2, -3, -4, 5], dtype=np.int32)
    rhs = np.array([3, 1, -6, 2, 5], dtype=np.int32)
    (out,) = execute(models[mod_int.name], lhs, rhs)
    np.testing.assert_array_equal(out, [2, 0, -3, 0, 0])

    lhs_f = np.array([-1.1, 2.1, -3.1, -4.1, 5.1], dtype=np.float32)
    rhs_f = np.array([3.2, 1.2, -6.2, 2.2, 5.2], dtype=np.float32)
    (out,) = execute(models[mod_float.name], lhs_f, rhs_f)
    np.testing.assert_allclose(
        out, [2.1, 0.9, -3.1, 0.3, 5.1], rtol=1e-5, atol=1e-5
    )


with _graph("logical", _BOOL_N, _BOOL_N) as logical:
    a, b = (v.tensor for v in logical.inputs)
    logical.output(
        ops.logical_and(a, b), ops.logical_xor(a, b), ops.logical_not(a)
    )


def test_logical(models: dict[str, Model]) -> None:
    """Computes `ops.logical_and`, `logical_xor` and `logical_not`."""
    a = np.array([True, True, False, False])
    b = np.array([True, False, True, False])
    and_, xor, not_ = execute(models[logical.name], a, b)
    np.testing.assert_array_equal(and_, [True, False, False, False])
    np.testing.assert_array_equal(xor, [False, True, True, False])
    np.testing.assert_array_equal(not_, [False, False, True, True])


with _graph("where", _BOOL_N, _F32_N, _F32_N) as where:
    cond, x, y = (v.tensor for v in where.inputs)
    where.output(ops.where(cond, x, y))

with _graph(
    "where_bool_scalar", _cpu(DType.int64, []), _cpu(DType.int64, [])
) as where_bool_scalar:
    lhs, rhs = (v.tensor for v in where_bool_scalar.inputs)
    where_bool_scalar.output(
        ops.where(
            ops.greater_equal(lhs, rhs),
            ops.constant(False, DType.bool, device=_CPU),
            ops.constant(True, DType.bool, device=_CPU),
        )
    )


def test_where(models: dict[str, Model]) -> None:
    """Selects with `ops.where`, over a symbolic dimension and over bools."""
    cond = np.array([True, False, True, True, False])
    x = np.array([-1.0, 2.0, -3.0, -4.0, 5.0], dtype=np.float32)
    y = np.array([3.0, 1.0, -6.0, 2.0, 5.0], dtype=np.float32)
    (out,) = execute(models[where.name], cond, x, y)
    np.testing.assert_array_equal(out, [-1.0, 1.0, -3.0, -4.0, 5.0])

    model = models[where_bool_scalar.name]
    for lhs, rhs, expected in [(-1, 0, True), (0, 0, False)]:
        (out,) = execute(
            model, np.array(lhs, dtype=np.int64), np.array(rhs, dtype=np.int64)
        )
        assert bool(out) is expected


with _graph("compare_float", _F32_N, _F32_N) as compare_float:
    a, b = (v.tensor for v in compare_float.inputs)
    compare_float.output(
        ops.equal(a, b),
        ops.greater(a, b),
        ops.greater_equal(a, b),
        ops.not_equal(a, b),
    )


def test_compare_float(models: dict[str, Model]) -> None:
    """Compares float32 values over a symbolic dimension."""
    a = np.array([1.0, 2.0, 3.0, -4.0, 0.5], dtype=np.float32)
    b = np.array([1.0, 3.0, 2.0, -4.0, -0.5], dtype=np.float32)
    equal, greater, greater_equal, not_equal = execute(
        models[compare_float.name], a, b
    )
    np.testing.assert_array_equal(equal, a == b)
    np.testing.assert_array_equal(greater, a > b)
    np.testing.assert_array_equal(greater_equal, a >= b)
    np.testing.assert_array_equal(not_equal, a != b)


_INT64_VALUES = [0, 1, 0, 1, 2, 3, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0]
_BOOL_VALUES = [0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0]

_INT64_SYMBOLIC = _cpu(DType.int64, ["d0", "d1", "d2"])

with _graph("compare_int64", _INT64_SYMBOLIC) as compare_int64:
    (x,) = (v.tensor for v in compare_int64.inputs)
    # The rebind checks d0 == 2, d1 == 2 and d2 == 4 at run time, which
    # lowers as identical(d0, d1, 2) and identical(d2, 4).
    values = ops.constant(
        np.array(_INT64_VALUES).reshape(2, 2, 4), DType.int64, device=_CPU
    ).rebind(x.shape, message="compare_int64 rebind")
    compare_int64.output(ops.equal(values, x), ops.not_equal(values, x))

with _graph("compare_bool", _cpu(DType.bool, [2, 2, 4])) as compare_bool:
    (x,) = (v.tensor for v in compare_bool.inputs)
    values = ops.constant(
        np.array(_BOOL_VALUES).reshape(2, 2, 4), DType.int64, device=_CPU
    ).cast(DType.bool)
    compare_bool.output(ops.equal(values, x), ops.not_equal(values, x))

_GREATER_LHS = [
    *[0, 2, 0, 6, 10, 4, 14, 15],
    *[15, 15, 4, 143, -3, 1432, -242, 24242],
]
# Differs from `_GREATER_LHS` at index 5 only, where it ties the shifted input.
_GREATER_EQUAL_LHS = [*_GREATER_LHS[:5], 6, *_GREATER_LHS[6:]]


def _int64_constant(values: list[int]) -> TensorValue:
    return ops.constant(
        np.array(values).reshape(2, 2, 4), DType.int64, device=_CPU
    )


with _graph(
    "compare_after_add", _cpu(DType.int64, [2, 2, 4])
) as compare_after_add:
    (x,) = (v.tensor for v in compare_after_add.inputs)
    shifted = _int64_constant(list(range(16))) + x
    compare_after_add.output(
        ops.greater(_int64_constant(_GREATER_LHS), shifted),
        ops.greater_equal(_int64_constant(_GREATER_EQUAL_LHS), shifted),
    )


@pytest.mark.parametrize("fill", [0, 1])
def test_compare_int64_and_bool(models: dict[str, Model], fill: int) -> None:
    """Compares int64 values over symbolic dimensions, and bool values."""
    x = np.full((2, 2, 4), fill, dtype=np.int64)
    values = np.array(_INT64_VALUES, dtype=np.int64).reshape(2, 2, 4)
    equal, not_equal = execute(models[compare_int64.name], x)
    np.testing.assert_array_equal(equal, values == x)
    np.testing.assert_array_equal(not_equal, values != x)

    # d0 == d1 but not 2: the check must compare each dim with 2.
    with pytest.raises(Exception, match="compare_int64 rebind"):
        execute(models[compare_int64.name], np.full((3, 3, 4), fill))

    b = np.full((2, 2, 4), bool(fill))
    bools = np.array(_BOOL_VALUES, dtype=bool).reshape(2, 2, 4)
    equal, not_equal = execute(models[compare_bool.name], b)
    np.testing.assert_array_equal(equal, bools == b)
    np.testing.assert_array_equal(not_equal, bools != b)


def test_compare_after_add(models: dict[str, Model]) -> None:
    """Compares int64 values with the result of an add fused before them."""
    x = np.ones((2, 2, 4), dtype=np.int64)
    greater, greater_equal = execute(models[compare_after_add.name], x)
    shifted = np.arange(16).reshape(2, 2, 4) + x
    np.testing.assert_array_equal(
        greater, np.array(_GREATER_LHS).reshape(2, 2, 4) > shifted
    )
    np.testing.assert_array_equal(
        greater_equal, np.array(_GREATER_EQUAL_LHS).reshape(2, 2, 4) >= shifted
    )


with _graph("cast_to_bool", _cpu(DType.float32, [5])) as cast_to_bool:
    cast_to_bool.output(cast_to_bool.inputs[0].tensor.cast(DType.bool))


def test_cast_to_bool(models: dict[str, Model]) -> None:
    """Casts float32 to bool: every nonzero value, fractions too, is true."""
    x = np.array([-1.5, -0.5, 0.0, 0.5, 1.5], dtype=np.float32)
    (out,) = execute(models[cast_to_bool.name], x)
    np.testing.assert_array_equal(out, [True, True, False, True, True])


_INT_MUL_DTYPES = [DType.int16, DType.uint16, DType.int32, DType.int64]
_INT_MUL_GRAPHS: dict[DType, Graph] = {}

for _dtype in _INT_MUL_DTYPES:
    with _graph(
        f"mul_relu_{_dtype}", _cpu(_dtype, [6]), _cpu(_dtype, [6])
    ) as _g:
        lhs, rhs = (v.tensor for v in _g.inputs)
        product = lhs * rhs
        _g.output(product, ops.relu(product))
    _INT_MUL_GRAPHS[_dtype] = _g


@pytest.mark.parametrize("dtype", _INT_MUL_DTYPES, ids=str)
def test_int_mul_relu(models: dict[str, Model], dtype: DType) -> None:
    """Multiplies integers and applies `ops.relu` to the product."""
    if dtype == DType.uint16:
        lhs = np.array([1, 0, 14, 4, 2, 0])
        rhs = np.array([0, 563, 129, 6, 4, 1])
    else:
        lhs = np.array([1, -2, 14, 4, -2, -6])
        rhs = np.array([-4, 563, 129, 6, -4, 1])
    np_dtype = dtype.to_numpy()
    product, relu = execute(
        models[_INT_MUL_GRAPHS[dtype].name],
        lhs.astype(np_dtype),
        rhs.astype(np_dtype),
    )
    np.testing.assert_array_equal(product, lhs * rhs)
    np.testing.assert_array_equal(relu, [0, 0, 1806, 24, 8, 0])


_BROADCAST_DTYPES = [DType.int32, DType.int64]
_BROADCAST_GRAPHS: dict[DType, Graph] = {}

for _dtype in _BROADCAST_DTYPES:
    with _graph(
        f"broadcasts_{_dtype}",
        _cpu(_dtype, [2, 2, 3]),
        _cpu(_dtype, [2, 1, 1]),
        _cpu(_dtype, [2, 1]),
        _cpu(_dtype, [3]),
    ) as _g:
        x, y, z, w = (v.tensor for v in _g.inputs)
        _g.output((y + x) * z - w)
    _BROADCAST_GRAPHS[_dtype] = _g


@pytest.mark.parametrize("dtype", _BROADCAST_DTYPES, ids=str)
def test_int_broadcasts(models: dict[str, Model], dtype: DType) -> None:
    """Adds, multiplies and subtracts integers broadcast from three shapes."""
    np_dtype = dtype.to_numpy()
    x = np.arange(1, 13, dtype=np_dtype).reshape(2, 2, 3)
    y = np.array([3, 0], dtype=np_dtype).reshape(2, 1, 1)
    z = np.array([5, 25], dtype=np_dtype).reshape(2, 1)
    w = np.array([1, 7, 8], dtype=np_dtype)
    (out,) = execute(models[_BROADCAST_GRAPHS[dtype].name], x, y, z, w)
    np.testing.assert_array_equal(
        out.flatten(), [19, 18, 22, 174, 193, 217, 34, 33, 37, 249, 268, 292]
    )


with _graph(
    "int_to_float_chain",
    _cpu(DType.int32, [2, 2, 2]),
    _cpu(DType.int32, [2, 2, 2]),
) as int_to_float_chain:
    p, q = (v.tensor for v in int_to_float_chain.inputs)
    int_to_float_chain.output(
        (p.cast(DType.float32) + q.cast(DType.float32)) * 0.25
    )


def test_int_to_float_chain(models: dict[str, Model]) -> None:
    """Casts two int32 inputs to float32, adds them and scales the sum."""
    p = np.arange(8, dtype=np.int32).reshape(2, 2, 2)
    q = np.ones((2, 2, 2), dtype=np.int32)
    (out,) = execute(models[int_to_float_chain.name], p, q)
    np.testing.assert_array_equal(out, (p + q).astype(np.float32) * 0.25)


_CHAIN_SHAPE = [20, 5, 1, 6]
_CHAIN_DIMS = ["d0", "d1", "d2", "d3"]
_CHAIN_OTHER_DIMS = ["e0", "e1", "e2", "e3"]

_BinaryOp = Callable[[TensorValue, TensorValue], TensorValue]
_Broadcast = Callable[[_BinaryOp, TensorValue, TensorValue], TensorValue]


def _run_time_broadcast(
    op: _BinaryOp, lhs: TensorValue, rhs: TensorValue
) -> TensorValue:
    """Applies ``op`` after broadcasting both operands to a shape computed at
    run time from their `mo.shape_of`, as a TensorFlow import does. The
    operands may have unrelated symbolic dims, which plain ``op`` rejects.
    """
    shape = run_time_ops.broadcast_shape(
        run_time_ops.shape_of(lhs), run_time_ops.shape_of(rhs)
    )
    return op(
        ops.broadcast_to(lhs, shape, out_dims=_CHAIN_DIMS),
        ops.broadcast_to(rhs, shape, out_dims=_CHAIN_DIMS),
    )


def _static_broadcast(
    op: _BinaryOp, lhs: TensorValue, rhs: TensorValue
) -> TensorValue:
    """Applies ``op``, broadcasting a scalar ``rhs`` by a constant shape."""
    if rhs.rank == 0:
        shape = ops.constant(np.array(_CHAIN_SHAPE), DType.int64, device=_CPU)
        rhs = ops.broadcast_to(rhs, shape, out_dims=_CHAIN_SHAPE)
    return op(lhs, rhs)


def _float_chain(
    x: TensorValue, y: TensorValue, broadcast: _Broadcast
) -> TensorValue:
    """Combines compares, a select, transcendental and rounding ops."""
    exp = ops.exp(ops.abs(x))
    selected = ops.where(broadcast(ops.greater, x, exp), x, exp)
    erf = ops.erf(broadcast(ops.mul, broadcast(ops.sub, x, ops.tanh(y)), x))
    half = ops.constant(0.5, DType.float32, device=_CPU)
    minus_half = ops.constant(-0.5, DType.float32, device=_CPU)
    base = broadcast(ops.add, exp, broadcast(ops.max, x, half))
    base = broadcast(ops.add, base, broadcast(ops.min, x, minus_half))
    base = broadcast(ops.add, selected, base)
    total = base
    for unary in (ops.log, ops.rsqrt, ops.log1p, ops.ceil, ops.floor):
        total = broadcast(ops.add, total, unary(base))
    return broadcast(ops.add, erf, total)


def _float_chain_reference(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    exp = np.exp(np.abs(x))
    selected = np.where(x > exp, x, exp)
    erf = np.vectorize(math.erf)((x - np.tanh(y)) * x).astype(np.float32)
    base = selected + (exp + np.maximum(x, 0.5) + np.minimum(x, -0.5))
    total = base + np.log(base) + 1 / np.sqrt(base) + np.log1p(base)
    return erf + (total + np.ceil(base) + np.floor(base))


def _bool_chain(
    flags: TensorValue, x: TensorValue, broadcast: _Broadcast
) -> TensorValue:
    """Combines `is_nan` and `is_inf` with bool and/equal/not_equal."""
    both = broadcast(ops.logical_and, ops.is_nan(x), flags)
    same = broadcast(ops.equal, both, ops.is_inf(x))
    return broadcast(ops.not_equal, same, flags)


with _graph(
    "float_chain_dynamic",
    TensorType(DType.float32, _CHAIN_DIMS, device=_CPU),
    TensorType(DType.float32, _CHAIN_OTHER_DIMS, device=_CPU),
) as float_chain_dynamic:
    x, y = (v.tensor for v in float_chain_dynamic.inputs)
    float_chain_dynamic.output(_float_chain(x, y, _run_time_broadcast))

with _graph(
    "float_chain_static",
    TensorType(DType.float32, _CHAIN_SHAPE, device=_CPU),
    TensorType(DType.float32, _CHAIN_SHAPE, device=_CPU),
) as float_chain_static:
    x, y = (v.tensor for v in float_chain_static.inputs)
    float_chain_static.output(_float_chain(x, y, _static_broadcast))

with _graph(
    "bool_chain_dynamic",
    TensorType(DType.bool, _CHAIN_DIMS, device=_CPU),
    TensorType(DType.float32, _CHAIN_OTHER_DIMS, device=_CPU),
) as bool_chain_dynamic:
    flags, x = (v.tensor for v in bool_chain_dynamic.inputs)
    bool_chain_dynamic.output(_bool_chain(flags, x, _run_time_broadcast))

with _graph(
    "bool_chain_static",
    TensorType(DType.bool, _CHAIN_SHAPE, device=_CPU),
    TensorType(DType.float32, _CHAIN_SHAPE, device=_CPU),
) as bool_chain_static:
    flags, x = (v.tensor for v in bool_chain_static.inputs)
    bool_chain_static.output(_bool_chain(flags, x, _static_broadcast))


@pytest.mark.parametrize(
    "graph",
    [float_chain_dynamic, float_chain_static],
    ids=["dynamic", "static"],
)
def test_float_chain(models: dict[str, Model], graph: Graph) -> None:
    """Runs a chain of float32 elementwise ops over symbolic dims, with
    operands broadcast at run time, and over a static shape.
    """
    rng = np.random.default_rng(0)
    x = rng.uniform(-20.0, 20.0, _CHAIN_SHAPE).astype(np.float32)
    y = rng.uniform(-20.0, 20.0, _CHAIN_SHAPE).astype(np.float32)
    (out,) = execute(models[graph.name], x, y)
    np.testing.assert_allclose(
        out, _float_chain_reference(x, y), rtol=1e-4, atol=1e-7
    )


@pytest.mark.parametrize(
    "graph",
    [bool_chain_dynamic, bool_chain_static],
    ids=["dynamic", "static"],
)
def test_bool_chain(models: dict[str, Model], graph: Graph) -> None:
    """Runs `is_nan` and `is_inf` into bool logic ops over symbolic dims, with
    operands broadcast at run time, and over a static shape.
    """
    rng = np.random.default_rng(0)
    flags = rng.random(_CHAIN_SHAPE) > 0.5
    x = rng.choice(
        np.array([0.0, 1.0, np.inf, np.nan, -np.inf], dtype=np.float32),
        size=_CHAIN_SHAPE,
    )
    (out,) = execute(models[graph.name], flags, x)
    expected = (np.logical_and(np.isnan(x), flags) == np.isinf(x)) != flags
    np.testing.assert_array_equal(out, expected)
