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
"""Traces one graph that dispatches to static-shape variants of a model."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from max import tree
from max.dtype import DType
from max.graph import (
    DeviceRef,
    Graph,
    Module,
    StaticDim,
    TensorType,
    TensorValue,
    Type,
    Value,
    ops,
)

__all__ = ["ShapeVariant", "trace_shape_dispatch"]


@dataclass(frozen=True)
class ShapeVariant:
    """One static-shape variant of a graph.

    Args:
        input_types: The variant's graph input types.
        forward: Builds the variant's outputs from one value per input.
        context: Returns a context that :func:`trace_shape_dispatch` enters
            while it builds the variant.
    """

    input_types: Sequence[Type[Any]]
    forward: Callable[..., Any]
    context: Callable[[], AbstractContextManager[object]] = field(
        default=contextlib.nullcontext
    )


def _static_dim(variant: ShapeVariant, index: int, axis: int) -> int:
    """Returns the size of a static dim of a variant's tensor input."""
    input_type = variant.input_types[index]
    assert isinstance(input_type, TensorType)
    return int(input_type.shape[axis])


def _join_input_types(
    variants: Sequence[ShapeVariant],
) -> tuple[list[Type[Any]], list[tuple[int, int]]]:
    """Returns input types every variant fits, and the dims they differ in.

    A dim the variants disagree on becomes symbolic. Each such dim is
    returned as its ``(input, axis)``.
    """
    joined: list[Type[Any]] = []
    varying: list[tuple[int, int]] = []
    for index, types in enumerate(
        zip(*(v.input_types for v in variants), strict=True)
    ):
        first = types[0]
        if all(t == first for t in types[1:]):
            joined.append(first)
            continue
        if not all(
            isinstance(t, TensorType)
            and t.dtype == first.dtype
            and t.device == first.device
            and len(t.shape) == len(first.shape)
            for t in types
        ):
            raise ValueError(
                f"Input {index} differs in more than its static dims: {types}"
            )
        dims: list[Any] = []
        for axis, axis_dims in enumerate(
            zip(*(t.shape for t in types), strict=True)
        ):
            if all(d == axis_dims[0] for d in axis_dims):
                dims.append(axis_dims[0])
                continue
            if not all(isinstance(d, StaticDim) for d in axis_dims):
                raise ValueError(
                    f"Input {index} axis {axis} varies but is not static"
                    f" in every variant: {axis_dims}"
                )
            dims.append(f"shape_dispatch_{index}_{axis}")
            varying.append((index, axis))
        joined.append(TensorType(first.dtype, dims, device=first.device))

    keys = [
        tuple(_static_dim(v, i, axis) for i, axis in varying) for v in variants
    ]
    if len(set(keys)) != len(keys):
        raise ValueError(f"Two variants take the same input shapes: {keys}")
    return joined, varying


def _matches(
    inputs: Sequence[Value[Any]],
    variant: ShapeVariant,
    varying: Sequence[tuple[int, int]],
) -> TensorValue:
    """Returns a host bool scalar: whether the inputs have the variant's shape."""
    match: TensorValue | None = None
    for i, axis in varying:
        expected = np.array([_static_dim(variant, i, axis)], dtype=np.int64)
        equal = ops.equal(
            ops.shape_to_tensor([inputs[i].tensor.shape[axis]]),
            ops.constant(expected, DType.int64, device=DeviceRef.CPU()),
        )
        match = equal if match is None else ops.logical_and(match, equal)
    assert match is not None
    return ops.reshape(match, [])


def trace_shape_dispatch(
    name: str,
    variants: Sequence[ShapeVariant],
    module: Module | None = None,
) -> Graph:
    """Traces one graph that runs the variant matching its input shapes.

    The graph takes inputs every variant fits: a dim the variants disagree on
    is symbolic. It runs the first variant whose static dims match the
    inputs, in an ``mo.if`` per variant, so each variant keeps static
    shapes and all of them share one set of weights. The compiler runs a
    weight transform that every variant makes once, ahead of the branches.
    Inputs that match no variant run the last one, whose shape assertions
    then fail.

    Args:
        name: The graph's name.
        variants: The variants, each with static shapes where they differ.
            Every variant returns its outputs in the same structure, with
            the same types.
        module: The MLIR module to add the graph to. Defaults to a new
            module.

    Returns:
        The traced graph.

    Raises:
        ValueError: If the variants differ in more than static dims, two
            take the same shapes, or two return their outputs in different
            structures.
    """
    joined, varying = _join_input_types(variants)
    treedefs: list[tree.TreeDef] = []

    def forward(*inputs: Value[Any]) -> Any:
        def run(variant: ShapeVariant) -> list[Value[Any]]:
            with variant.context():
                narrowed = [
                    value.tensor.rebind(variant_type.shape)
                    if isinstance(variant_type, TensorType)
                    and value.type != variant_type
                    else value
                    for value, variant_type in zip(
                        inputs, variant.input_types, strict=True
                    )
                ]
                leaves, treedef = tree.flatten(variant.forward(*narrowed))
            # ops.cond checks only the leaf types, so outputs in another
            # structure would be read as the first variant's.
            if treedefs and treedef != treedefs[0]:
                raise ValueError(
                    f"Variant {len(treedefs)} returns its outputs in a"
                    " different structure than variant 0"
                )
            treedefs.append(treedef)
            return leaves

        def dispatch(remaining: Sequence[ShapeVariant]) -> Sequence[Value[Any]]:
            if len(remaining) == 1:
                return run(remaining[0])
            return ops.cond(
                _matches(inputs, remaining[0], varying),
                None,
                lambda: run(remaining[0]),
                lambda: dispatch(remaining[1:]),
            )

        results = dispatch(variants)
        return tree.unflatten(treedefs[0], iter(results))

    return Graph(name, forward, input_types=joined, module=module)
