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
"""Executes CPU conv2d graphs through the graph compiler.

The cases cover the graph forms that take a distinct lowering on CPU:
symbolic input and filter shapes, whose output dims come from the conv shape
function; fused epilogue chains, including one that reads a transposed
operand; and constant filters that the compiler transposes and packs at
compile time.

Every graph is built into one `Module` at import and compiled by a single
`load_all`: each compile has a fixed cost that is most of the cost of these
small graphs.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from fusion_utils import check_fusion, execute
from max._core.dialects import kgen, mo
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import DeviceRef, Graph, Module, TensorType, ops
from max.graph.type import FilterLayout

_MODULE = Module()
_CPU = DeviceRef.CPU()


def _graph(name: str, *shapes: list[int | str]) -> Graph:
    """A CPU graph in the shared module with float32 inputs."""
    types = [TensorType(DType.float32, s, device=_CPU) for s in shapes]
    return Graph(name, input_types=types, module=_MODULE)


def _random(seed: int, *shape: int) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(shape, np.float32)


def _torch_conv2d(
    x: np.ndarray,
    rscf_filter: np.ndarray,
    stride: tuple[int, int] = (1, 1),
    padding: tuple[int, int] = (0, 0),
    groups: int = 1,
) -> np.ndarray:
    """Runs torch's conv2d on an NHWC input and an RSCF filter, returning
    NHWC."""
    out = F.conv2d(
        torch.from_numpy(x).permute(0, 3, 1, 2),
        torch.from_numpy(rscf_filter).permute(3, 2, 0, 1),
        stride=stride,
        padding=padding,
        groups=groups,
    )
    return out.permute(0, 2, 3, 1).numpy()


@pytest.fixture(scope="module")
def models(session: InferenceSession) -> dict[str, Model]:
    return session.load_all(_MODULE)


# Every input and filter dim is symbolic; the filter comes from an
# elementwise op, as in a graph that computes its weights.
_DYNAMIC_CONVS = {
    "plain": ((1, 1), (0, 0, 0, 0)),
    "strided": ((2, 2), (0, 0, 0, 0)),
    "padded": ((1, 1), (1, 1, 0, 0)),
}
_DYNAMIC_CONV_GRAPHS: dict[str, Graph] = {}
for _name, (_stride, _padding) in _DYNAMIC_CONVS.items():
    with _graph(
        f"conv_dynamic_{_name}", ["n", "h", "w", "c"], ["r", "s", "c", "f"]
    ) as _g:
        x, w = (v.tensor for v in _g.inputs)
        _g.output(ops.conv2d(x, w + w, stride=_stride, padding=_padding))
    _DYNAMIC_CONV_GRAPHS[_name] = _g


@pytest.mark.parametrize("name", list(_DYNAMIC_CONVS))
def test_conv_dynamic_shapes(models: dict[str, Model], name: str) -> None:
    """A conv with symbolic input and filter dims computes its output shape
    at run time."""
    stride, padding = _DYNAMIC_CONVS[name]
    x, w = _random(0, 1, 5, 5, 3), _random(1, 3, 3, 3, 2)
    (out,) = execute(models[_DYNAMIC_CONV_GRAPHS[name].name], x, w)
    expected = _torch_conv2d(x, w + w, stride, (padding[0], padding[2]))
    np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-5)


_GROUPED_FILTER = _random(2, 3, 3, 1, 3)

with _graph("conv_dynamic_grouped", ["n", "h", "w", 3]) as conv_dynamic_grouped:
    (x,) = (v.tensor for v in conv_dynamic_grouped.inputs)
    w = ops.constant(_GROUPED_FILTER, DType.float32, device=_CPU)
    conv_dynamic_grouped.output(ops.conv2d(x, w + w, groups=3))


def test_conv_dynamic_grouped(models: dict[str, Model]) -> None:
    """A three-group conv over a symbolic input runs with a constant filter."""
    x = _random(3, 1, 5, 5, 3)
    (out,) = execute(models[conv_dynamic_grouped.name], x)
    expected = _torch_conv2d(x, 2 * _GROUPED_FILTER, groups=3)
    np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-5)


with _graph(
    "conv_dynamic_batch", ["n", 4, 6, 5], [2, 3, 5, 7]
) as conv_dynamic_batch:
    x, w = (v.tensor for v in conv_dynamic_batch.inputs)
    conv_dynamic_batch.output(ops.conv2d(x, w))


def test_conv_dynamic_batch(models: dict[str, Model]) -> None:
    """A conv with a symbolic batch dim and an RSCF graph-input filter runs
    at batch 11."""
    x, w = _random(4, 11, 4, 6, 5), _random(5, 2, 3, 5, 7)
    (out,) = execute(models[conv_dynamic_batch.name], x, w)
    np.testing.assert_allclose(out, _torch_conv2d(x, w), rtol=1e-5, atol=1e-5)


with _graph(
    "conv_bias_relu", [1, 5, 5, 2], [3, 3, 2, 19], [19]
) as conv_bias_relu:
    x, w, bias = (v.tensor for v in conv_bias_relu.inputs)
    conv_bias_relu.output(ops.relu(ops.conv2d(x, w) + bias))

with _graph(
    "conv_strided_transposed_addend", [1, 8, 7, 2], [4, 3, 2, 5], [1, 3, 5, 2]
) as conv_strided_transposed_addend:
    x, w, c = (v.tensor for v in conv_strided_transposed_addend.inputs)
    conv_strided_transposed_addend.output(
        ops.conv2d(x, w, stride=(2, 3)) * 0.5 + ops.permute(c, [0, 1, 3, 2])
    )

with _graph(
    "conv_batched_transposed_addend_relu",
    [3, 5, 8, 2],
    [2, 5, 2, 3],
    [2, 3, 2, 3],
) as conv_batched_transposed_addend_relu:
    x, w, c = (v.tensor for v in conv_batched_transposed_addend_relu.inputs)
    conv_batched_transposed_addend_relu.output(
        ops.relu(
            ops.conv2d(x, w, stride=(3, 2)) * 0.5 + ops.permute(c, [1, 0, 2, 3])
        )
    )


def test_conv_epilogue_bias_relu(models: dict[str, Model]) -> None:
    """A broadcast bias add and a relu fuse into the conv as its epilogue."""
    model = models[conv_bias_relu.name]
    check_fusion(model, r"mo\.conv.*mo\.add.*mo\.relu")
    x, w = np.ones((1, 5, 5, 2), np.float32), np.ones((3, 3, 2, 19), np.float32)
    bias = np.arange(-19, 0, dtype=np.float32)
    (out,) = execute(model, x, w, bias)
    # Each output sums 3 * 3 * 2 ones, so the channels read relu(18 + bias).
    np.testing.assert_array_equal(
        out, np.broadcast_to(np.maximum(18.0 + bias, 0.0), (1, 3, 3, 19))
    )


def test_conv_epilogue_strided_transposed_addend(
    models: dict[str, Model],
) -> None:
    """A strided conv epilogue scales the result and adds an operand read
    through a transpose, fused into the conv."""
    model = models[conv_strided_transposed_addend.name]
    check_fusion(model, r"mo\.conv.*mo\.add")
    x, w = _random(6, 1, 8, 7, 2), _random(7, 4, 3, 2, 5)
    c = np.arange(-15, 15, dtype=np.float32).reshape(1, 3, 5, 2)
    (out,) = execute(model, x, w, c)
    expected = _torch_conv2d(x, w, (2, 3)) * 0.5 + c.transpose(0, 1, 3, 2)
    np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-5)


def test_conv_epilogue_batched_transposed_addend_relu(
    models: dict[str, Model],
) -> None:
    """A batched strided conv epilogue scales, adds an operand read through
    a transpose and applies relu, fused into the conv."""
    model = models[conv_batched_transposed_addend_relu.name]
    check_fusion(model, r"mo\.conv.*mo\.relu")
    x, w = _random(8, 3, 5, 8, 2), _random(9, 2, 5, 2, 3)
    c = np.arange(-18, 18, dtype=np.float32).reshape(2, 3, 2, 3)
    (out,) = execute(model, x, w, c)
    expected = np.maximum(
        _torch_conv2d(x, w, (3, 2)) * 0.5 + c.transpose(1, 0, 2, 3), 0.0
    )
    np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-5)


# FCRS: two output channels, three input channels, a 3x3 window.
_FCRS_FILTER = _random(10, 2, 3, 3, 3)

with _graph("conv_constant_fcrs_filter", [1, 5, 5, 3]) as conv_constant_fcrs:
    (x,) = (v.tensor for v in conv_constant_fcrs.inputs)
    conv_constant_fcrs.output(
        ops.conv2d(
            x,
            ops.constant(_FCRS_FILTER, DType.float32, device=_CPU),
            filter_layout=FilterLayout.FCRS,
        )
    )


def test_conv_constant_fcrs_filter(models: dict[str, Model]) -> None:
    """An inline-constant FCRS filter is transposed to RSCF and packed at
    compile time by constant folding."""
    x = _random(11, 1, 5, 5, 3)
    (out,) = execute(models[conv_constant_fcrs.name], x)
    expected = _torch_conv2d(x, _FCRS_FILTER.transpose(2, 3, 1, 0))
    np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-5)


# RSCF [2, 2, 1, 1] holding 1, 2, 3, 4 in row-major order.
_PACKED_FILTER = np.arange(1, 5, dtype=np.float32).reshape(2, 2, 1, 1)

with _graph(
    "conv_constant_filter", [4, 3, 3, 1], [4, 3, 3, 1]
) as conv_constant_filter:
    x, y = (v.tensor for v in conv_constant_filter.inputs)
    w = ops.constant(_PACKED_FILTER, DType.float32, device=_CPU)
    conv_constant_filter.output(
        ops.conv2d(x, w), ops.conv2d(y, ops.transpose(w, 0, 1))
    )


def test_conv_constant_filter_packing(models: dict[str, Model]) -> None:
    """A constant RSCF filter, and its transpose, are packed at compile time
    and give the same results as torch."""
    ones = np.ones((4, 3, 3, 1), np.float32)
    x = _random(12, 4, 3, 3, 1)
    plain, transposed = execute(models[conv_constant_filter.name], ones, x)
    # Each 2x2 window of ones sums the filter, 1 + 2 + 3 + 4.
    np.testing.assert_array_equal(plain, np.full((4, 2, 2, 1), 10.0))
    expected = _torch_conv2d(x, _PACKED_FILTER.transpose(1, 0, 2, 3))
    np.testing.assert_allclose(transposed, expected, rtol=1e-5, atol=1e-5)


# `ops.conv2d` takes only int strides, so this graph builds `mo.conv` directly
# to feed it a run-time strides tensor. The output height and width then come
# from the conv shape function at run time, while the constant filter is still
# packed at compile time.
with Graph(
    "conv_constant_filter_runtime_strides",
    input_types=[
        TensorType(DType.float32, [4, 3, 3, 1], device=_CPU),
        TensorType(DType.int64, [2], device=_CPU),
    ],
    module=_MODULE,
) as conv_constant_filter_runtime_strides:
    x, strides = (v.tensor for v in conv_constant_filter_runtime_strides.inputs)
    w = ops.constant(_PACKED_FILTER, DType.float32, device=_CPU)
    conv_constant_filter_runtime_strides.output(
        Graph.current._add_op_generated(
            mo.ConvOp,
            TensorType(DType.float32, [4, "out_h", "out_w", 1], device=_CPU),
            x,
            ops.rebind(w, w.shape, layout=FilterLayout.RSCF),
            strides,
            ops.constant(np.ones(2, np.int64), DType.int64, _CPU),
            ops.constant(np.zeros(4, np.int64), DType.int64, _CPU),
            ops.constant(1, DType.int64, _CPU),
            "NHWC",
            "",
            kgen.ParamDeclArrayAttr([]),
        )[0].tensor
    )


def test_conv_constant_filter_runtime_strides(
    models: dict[str, Model],
) -> None:
    """A conv with a packed constant filter and run-time strides sizes its
    output from the strides of each run."""
    model = models[conv_constant_filter_runtime_strides.name]
    ones = np.ones((4, 3, 3, 1), np.float32)
    (unit_stride,) = execute(model, ones, np.array([1, 1], np.int64))
    np.testing.assert_array_equal(unit_stride, np.full((4, 2, 2, 1), 10.0))
    for seed, stride in [(13, (2, 2)), (14, (1, 2))]:
        x = _random(seed, 4, 3, 3, 1)
        (out,) = execute(model, x, np.array(stride, np.int64))
        expected = _torch_conv2d(x, _PACKED_FILTER, stride)
        np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-5)
