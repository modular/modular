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
"""Tests for max.pipelines.lib.shape_dispatch."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator

import pytest
from max.dtype import DType
from max.graph import (
    DeviceRef,
    StaticDim,
    TensorType,
    TensorValue,
    Weight,
    ops,
)
from max.pipelines.lib.shape_dispatch import ShapeVariant, trace_shape_dispatch

_CPU = DeviceRef.CPU()
_SCALE = TensorType(DType.float32, [], device=_CPU)


def _rows(n: int, dtype: DType = DType.float32) -> TensorType:
    return TensorType(dtype, [n, 4], device=_CPU)


def _column_sums() -> Callable[..., TensorValue]:
    # Each variant declares its own weight, as each traces its own copy of a
    # model; the graph binds both by name.
    weight = Weight("weight", DType.float32, [4], _CPU)

    def forward(rows: TensorValue, scale: TensorValue) -> TensorValue:
        return ops.sum(rows, axis=0) * weight * scale

    return forward


def _variant(n: int, traced: list[int] | None = None) -> ShapeVariant:
    @contextlib.contextmanager
    def record() -> Iterator[None]:
        if traced is not None:
            traced.append(n)
        yield

    return ShapeVariant(
        input_types=[_rows(n), _SCALE],
        forward=_column_sums(),
        context=record,
    )


def test_dispatch_joins_inputs_and_runs_each_variant_in_a_branch() -> None:
    traced: list[int] = []

    graph = trace_shape_dispatch(
        "dispatch", [_variant(n, traced) for n in (2, 8, 32)]
    )

    rows, scale = (value.type for value in graph.inputs)
    assert isinstance(rows, TensorType)
    assert not isinstance(rows.shape[0], StaticDim)
    assert rows.shape[1] == StaticDim(4)
    assert scale == _SCALE
    assert graph.output_types == [TensorType(DType.float32, [1, 4], _CPU)]
    assert traced == [2, 8, 32]
    # One mo.if per variant but the last, which runs in the final else.
    assert str(graph._mlir_op).count("mo.if") == 2


def test_dispatch_rejects_variants_that_differ_in_dtype() -> None:
    variants = [
        _variant(2),
        ShapeVariant([_rows(8, DType.float16), _SCALE], _column_sums()),
    ]

    with pytest.raises(ValueError, match="more than its static dims"):
        trace_shape_dispatch("dispatch", variants)


def test_dispatch_rejects_variants_with_the_same_shapes() -> None:
    with pytest.raises(ValueError, match="same input shapes"):
        trace_shape_dispatch(
            "dispatch", [_variant(2), _variant(8), _variant(2)]
        )


def test_dispatch_rejects_variants_with_different_output_structures() -> None:
    def keyed(n: int, keys: tuple[str, str]) -> ShapeVariant:
        column_sums = _column_sums()

        def forward(
            rows: TensorValue, scale: TensorValue
        ) -> dict[str, TensorValue]:
            sums = column_sums(rows, scale)
            return {keys[0]: sums, keys[1]: sums}

        return ShapeVariant([_rows(n), _SCALE], forward)

    # The outputs have the same types, so only their keys tell them apart.
    variants = [keyed(2, ("hidden", "logits")), keyed(8, ("logits", "next"))]

    with pytest.raises(ValueError, match="different structure"):
        trace_shape_dispatch("dispatch", variants)


def test_dispatch_rejects_a_varying_dim_that_is_not_static() -> None:
    symbolic = TensorType(DType.float32, ["rows", 4], device=_CPU)
    variants = [
        _variant(2),
        ShapeVariant([symbolic, _SCALE], _column_sums()),
    ]

    with pytest.raises(ValueError, match="not static"):
        trace_shape_dispatch("dispatch", variants)
