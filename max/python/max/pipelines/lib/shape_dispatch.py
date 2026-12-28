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
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import Any, TypeVar

import numpy as np
from max import tree
from max.dtype import DType
from max.graph import (
    DeviceRef,
    Dim,
    Graph,
    GraphOutputs,
    Module,
    StaticDim,
    SymbolicDim,
    TensorType,
    TensorValue,
    Type,
    Value,
    ops,
)

__all__ = [
    "REFUSAL_MESSAGE",
    "RaggedPadding",
    "ShapeVariant",
    "StepLimits",
    "dispatch_dim_names",
    "dispatch_input_types",
    "dispatch_shapes",
    "pin_static_dims",
    "trace_shape_dispatch",
    "varying_inputs",
]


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


def _dim_name(index: int, axis: int) -> str:
    """Returns the name of a dispatch graph dim that a variant cannot share."""
    return f"shape_dispatch_{index}_{axis}"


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
            dims.append(_dim_name(index, axis))
            varying.append((index, axis))
        joined.append(TensorType(first.dtype, dims, device=first.device))

    _check_distinct(variants, varying)
    return joined, varying


def _check_distinct(
    variants: Sequence[ShapeVariant], varying: Sequence[tuple[int, int]]
) -> None:
    keys = [
        tuple(_static_dim(v, i, axis) for i, axis in varying) for v in variants
    ]
    if len(set(keys)) != len(keys):
        raise ValueError(f"Two variants take the same input shapes: {keys}")


def _fallback_varying(
    variants: Sequence[ShapeVariant], fallback: ShapeVariant
) -> list[tuple[int, int]]:
    """Returns the dims the variants pin from the fallback's symbolic ones.

    Each variant takes the fallback's input types
    with some symbolic dims made static, and every variant pins the same dims.
    Each such dim is returned as its ``(input, axis)``.
    """
    pinned: set[tuple[int, int]] = set()
    for variant in variants:
        for index, (variant_type, fallback_type) in enumerate(
            zip(variant.input_types, fallback.input_types, strict=True)
        ):
            if variant_type == fallback_type:
                continue
            if not (
                isinstance(variant_type, TensorType)
                and isinstance(fallback_type, TensorType)
                and variant_type.dtype == fallback_type.dtype
                and variant_type.device == fallback_type.device
                and variant_type.rank == fallback_type.rank
            ):
                raise ValueError(
                    f"Input {index} differs from the fallback's in more than"
                    f" its static dims: {variant_type}, {fallback_type}"
                )
            for axis, (dim, fallback_dim) in enumerate(
                zip(variant_type.shape, fallback_type.shape, strict=True)
            ):
                if dim == fallback_dim:
                    continue
                if not (
                    isinstance(dim, StaticDim)
                    and isinstance(fallback_dim, SymbolicDim)
                ):
                    raise ValueError(
                        f"Input {index} axis {axis} is {dim} in a variant,"
                        f" which does not pin the fallback's {fallback_dim}"
                    )
                pinned.add((index, axis))
    varying = sorted(pinned)
    if not varying:
        raise ValueError("The variants pin no symbolic dim of the fallback")
    for index, axis in varying:
        dims = []
        for variant in variants:
            input_type = variant.input_types[index]
            assert isinstance(input_type, TensorType)
            dims.append(input_type.shape[axis])
        if not all(isinstance(d, StaticDim) for d in dims):
            raise ValueError(
                f"Input {index} axis {axis} varies but is not static"
                f" in every variant: {dims}"
            )
    _check_distinct(variants, varying)
    return varying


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


_V = TypeVar("_V", bound=ShapeVariant)
_T = TypeVar("_T")


def _has_shape(value: object) -> bool:
    return hasattr(value, "shape") and hasattr(value, "dtype")


def pin_static_dims(input_types: _T, dims: Mapping[str, int]) -> _T:
    """Pins named symbolic dims of a graph's input types to static sizes.

    Builds a variant's input types from a graph's symbolic ones. The dims
    are keyed by the symbolic name the inputs declare, such as
    ``total_seq_len``. Every input that declares a named dim is pinned, and
    a name no input declares is refused, so a pin cannot silently miss its
    input.

    Args:
        input_types: The graph's input types: a sequence, or a tree whose
            leaves are the inputs.
        dims: The static size of each named dim to pin.

    Returns:
        ``input_types`` with every named dim replaced by its static size,
        with the same structure.

    Raises:
        ValueError: If ``dims`` names a dim no input declares, or a size is
            not an integer.
    """
    for name, size in dims.items():
        if not isinstance(size, int):
            raise ValueError(f"dim {name} must pin to an integer size")
    seen: set[str] = set()
    declared: set[str] = set()

    def pin(dim: Dim) -> Dim | int:
        if not isinstance(dim, SymbolicDim):
            return dim
        declared.add(dim.name)
        if dim.name not in dims:
            return dim
        seen.add(dim.name)
        return dims[dim.name]

    def pin_leaf(leaf: Any) -> Any:
        return leaf.__class__(
            leaf.dtype, [pin(dim) for dim in leaf.shape], leaf.device
        )

    pinned = tree.map(pin_leaf, input_types, leaf=_has_shape)
    if unseen := dims.keys() - seen:
        raise ValueError(
            f"no input declares the dims {sorted(unseen)}; the inputs'"
            f" symbolic dims are {sorted(declared)}"
        )
    return pinned


REFUSAL_MESSAGE = "shape dispatch refused the step: no variant holds it"
"""The run-time error of a padded dispatch graph given a step it cannot run."""


@dataclass(frozen=True)
class StepLimits:
    """The steps a padded dispatch graph runs. It refuses every other step.

    A step runs when it has one row of 1 to ``one_row_tokens`` tokens, or
    when its rows all have the same ``n`` tokens and it has at most
    ``rows_by_row_tokens[n]`` rows. When one-row variants serve prefill and
    multi-row variants serve decode, the first bounds a prefill step and the
    second a decode step, so a scheduler can keep its steps inside them.

    The limits cover rows and tokens only. To fix an axis that is matched
    exactly, such as the draft width, pass ``RaggedPadding.limits`` only
    the variants that accept one value of it.

    Args:
        one_row_tokens: The most tokens of a one-row step, or 0 if no
            variant has one row.
        rows_by_row_tokens: The most rows of a step with the key's tokens in
            every row.
    """

    one_row_tokens: int
    rows_by_row_tokens: Mapping[int, int]

    def accepts(self, row_tokens: Sequence[int]) -> bool:
        """Returns whether a step with these tokens per row runs."""
        if len(row_tokens) == 1 and 1 <= row_tokens[0] <= self.one_row_tokens:
            return True
        return (
            bool(row_tokens)
            and len(set(row_tokens)) == 1
            and len(row_tokens) <= self.rows_by_row_tokens.get(row_tokens[0], 0)
        )


@dataclass(frozen=True)
class RaggedPadding:
    """Pads an unpadded ragged step into a variant's static shapes.

    An opt-in extension of ``trace_shape_dispatch`` for backends that compile
    only static shapes. The graph takes the step's real rows and tokens and
    pads its inputs on the host, so the caller never pads. It runs the
    variant with the fewest tokens, then rows, that holds the step, so the
    order of the variants does not matter. A variant of one row holds one
    row of up to its tokens, with the slack after the last row offset. A
    variant of several rows holds up to its rows with exactly its tokens per
    row in every row, and its pad rows continue the row offsets at that
    rate. ``limits`` lists the steps that run.

    The caller must pass canonical row offsets. They start at zero, end at
    the token count, and never decrease. The graph refuses offsets that do
    not start at zero and end at the token count. Each input in
    ``row_offsets_copies`` must hold the same values as ``row_offsets``,
    which the graph does not check.

    Args:
        tokens: The token input's index. Its first axis is the step's tokens.
        row_offsets: The row offsets input's index. Its first axis is the
            step's rows plus one.
        fills: The pad value of each other input padded along its first
            axis, by index. The caller picks values that a pad row can read
            safely. For example, a KV pool that keeps page 0 as a null
            block, as Jenga does, fills a lookup table with 0.
        trim_outputs: Maps each output cut back to the step's rows along its
            first axis to its length per row there. A variant's output must
            have its rows times that length on that axis. Other outputs keep
            the variant's shape, which must be the same in every variant.
        row_offsets_copies: Other inputs that hold the step's row offsets,
            such as a host copy. They are padded as ``row_offsets`` is.

    Inputs may also vary in an axis other than the first, such as the width
    of a step's draft tokens. The graph pads none of those: a step runs a
    variant only when they match it exactly.
    """

    tokens: int
    row_offsets: int
    fills: Mapping[int, int | float] = field(default_factory=dict)
    trim_outputs: Mapping[int, int] = field(default_factory=lambda: {0: 1})
    row_offsets_copies: Sequence[int] = ()

    def padded(self) -> set[int]:
        """Returns the indices of the inputs this padding pads."""
        return {
            self.tokens,
            self.row_offsets,
            *self.row_offsets_copies,
            *self.fills,
        }

    def limits(self, variants: Sequence[ShapeVariant]) -> StepLimits:
        """Returns the row and token limits of a graph over ``variants``.

        Pass only the variants that accept one value of each axis that is
        matched exactly, such as the draft width.

        Raises:
            ValueError: If the variants differ in an axis that is matched
                exactly.
        """
        if exact := [(i, axis) for i, axis in varying_inputs(variants) if axis]:
            raise ValueError(
                f"The variants differ in exactly matched dims {exact}; pass"
                " the variants for one draft width"
            )
        one_row = 0
        rows_by_row_tokens: dict[int, int] = {}
        for variant in variants:
            rows, tokens = _rows_of(variant, self), _tokens_of(variant, self)
            if rows == 1:
                one_row = max(one_row, tokens)
            else:
                per_row = tokens // rows
                rows_by_row_tokens[per_row] = max(
                    rows_by_row_tokens.get(per_row, 0), rows
                )
        return StepLimits(one_row, rows_by_row_tokens)


def _rows_of(variant: ShapeVariant, padding: RaggedPadding) -> int:
    return _static_dim(variant, padding.row_offsets, 0) - 1


def _tokens_of(variant: ShapeVariant, padding: RaggedPadding) -> int:
    return _static_dim(variant, padding.tokens, 0)


def varying_inputs(variants: Sequence[ShapeVariant]) -> list[tuple[int, int]]:
    """Returns the dims the variants' inputs differ in, as ``(input, axis)``.

    These dims are symbolic in the dispatch graph's inputs. With padding,
    the graph pads the first axes the padding selects, and a step must
    match every later axis exactly.
    """
    return _join_input_types(variants)[1]


def dispatch_input_types(
    variants: Sequence[ShapeVariant],
    padding: RaggedPadding | None = None,
    fallback: ShapeVariant | None = None,
) -> list[Type[Any]]:
    """Returns the input types of a graph that dispatches to ``variants``.

    A caller of ``dispatch_shapes`` builds its graph with these types. With
    ``padding``, the inputs it pads take any size along their first axis and
    live on the host, where the graph pads them. Each dim that varies or
    that the padding pads takes a name of its own, so it cannot bind to a
    dim of the same name inside a variant.
    With ``fallback``, the graph takes the fallback's input types.
    """
    if fallback is not None:
        _check_fallback(variants, padding, fallback)
        return list(fallback.input_types)
    joined, _ = _join_input_types(variants)
    if padding is None:
        return joined
    padded = padding.padded()
    out: list[Type[Any]] = []
    for index, joined_type in enumerate(joined):
        if index not in padded:
            out.append(joined_type)
            continue
        assert isinstance(joined_type, TensorType)
        out.append(
            TensorType(
                joined_type.dtype,
                [_dim_name(index, 0), *joined_type.shape[1:]],
                device=DeviceRef.CPU(),
            )
        )
    return out


def dispatch_dim_names(
    variants: Sequence[ShapeVariant],
    padding: RaggedPadding | None,
    symbolic: Sequence[Type[Any]],
) -> dict[str, str]:
    """Returns the dim each symbolic dim of the dispatch graph stands for.

    ``dispatch_input_types`` names the dims it leaves symbolic itself, so
    they cannot bind to a dim of the same name inside a variant. This maps
    each to the dim of ``symbolic``, the input types the variants were
    pinned from, at its place, such as ``total_seq_len``. A caller bounds
    the graph's inputs by those names.
    A graph with a ``fallback`` keeps the fallback's dim names
    and needs no map.
    """
    _, varying = _join_input_types(variants)
    free = set(varying)
    if padding is not None:
        free |= {(index, 0) for index in padding.padded()}
    names: dict[str, str] = {}
    for index, axis in sorted(free):
        named = symbolic[index]
        assert isinstance(named, TensorType)
        dim = named.shape[axis]
        if isinstance(dim, SymbolicDim):
            names[_dim_name(index, axis)] = dim.name
    return names


def _check_fallback(
    variants: Sequence[ShapeVariant],
    padding: RaggedPadding | None,
    fallback: ShapeVariant,
) -> list[tuple[int, int]]:
    """Returns the dims the variants pin from the fallback's symbolic ones.

    Raises:
        ValueError: If ``padding`` is set too,
            or a variant is not the fallback with symbolic dims made static.
    """
    if padding is not None:
        raise ValueError(
            "A fallback runs the steps that padding refuses, so pass only one"
            " of them"
        )
    return _fallback_varying(variants, fallback)


def _check_padding(
    variants: Sequence[_V],
    varying: Sequence[tuple[int, int]],
    padding: RaggedPadding,
) -> list[_V]:
    """Returns the variants in the order the graph tries them.

    Raises:
        ValueError: If the padding cannot pad a step into some variant.
    """
    unpadded = sorted(
        {(i, axis) for i, axis in varying if not axis}
        - {(i, 0) for i in padding.padded()}
    )
    if unpadded:
        raise ValueError(
            f"Inputs vary in first dims the padding does not pad: {unpadded}"
        )
    for variant in variants:
        rows, tokens = _rows_of(variant, padding), _tokens_of(variant, padding)
        if rows < 1 or tokens % rows:
            raise ValueError(
                f"A variant has {rows} rows and {tokens} tokens; its tokens"
                " must be a multiple of its rows"
            )
    return sorted(
        variants, key=lambda v: (_tokens_of(v, padding), _rows_of(v, padding))
    )


def _uniform_rows(offsets: TensorValue, per_row: int) -> TensorValue:
    """Returns a host bool ``[1]``: whether every row has ``per_row`` tokens."""
    rows = offsets.shape[0] - 1
    starts = ops.slice_tensor(offsets, [(slice(0, TensorValue(rows)), rows)])
    ends = ops.slice_tensor(offsets, [(slice(1, None), rows)])
    same = ops.equal(
        ends - starts,
        ops.constant(per_row, offsets.dtype, device=DeviceRef.CPU()),
    )
    # A trailing true keeps the reduction defined when there are no rows.
    same = ops.concat(
        [
            same,
            ops.broadcast_to(
                ops.constant(True, DType.bool, device=DeviceRef.CPU()), [1]
            ),
        ],
        axis=0,
    )
    return ops.min(ops.cast(same, DType.int32), axis=0) == 1


def _canonical_offsets(
    inputs: Sequence[Value[Any]], padding: RaggedPadding
) -> TensorValue:
    """Returns a host bool scalar: whether the offsets are canonical.

    Canonical offsets start at zero and end at the token count.
    """
    offsets = inputs[padding.row_offsets].tensor
    tokens = ops.cast(
        ops.shape_to_tensor([inputs[padding.tokens].tensor.shape[0]]),
        offsets.dtype,
    )
    first = ops.slice_tensor(offsets, [slice(0, 1)])
    last = ops.slice_tensor(offsets, [slice(-1, None)])
    return ops.reshape(ops.logical_and(first == 0, last == tokens), [])


def _fits(
    inputs: Sequence[Value[Any]],
    variant: ShapeVariant,
    padding: RaggedPadding,
    varying: Sequence[tuple[int, int]],
    canonical: TensorValue,
) -> TensorValue:
    """Returns a host bool scalar: whether the step fits the variant.

    The varying dims past the first axis must match the variant's exactly.
    """
    offsets = inputs[padding.row_offsets].tensor
    rows = ops.shape_to_tensor([offsets.shape[0]]) - 1
    tokens = ops.shape_to_tensor([inputs[padding.tokens].tensor.shape[0]])
    v_rows, v_tokens = _rows_of(variant, padding), _tokens_of(variant, padding)
    if v_rows == 1:
        fits = ops.logical_and(
            rows == 1, ops.logical_and(tokens >= 1, tokens <= v_tokens)
        )
    else:
        per_row = v_tokens // v_rows
        fits = ops.logical_and(
            ops.logical_and(rows >= 1, rows <= v_rows),
            ops.logical_and(
                tokens == rows * per_row, _uniform_rows(offsets, per_row)
            ),
        )
    fits = ops.logical_and(ops.reshape(fits, []), canonical)
    if exact := [(i, axis) for i, axis in varying if axis]:
        fits = ops.logical_and(fits, _matches(inputs, variant, exact))
    return fits


def _pad_first_axis(
    value: TensorValue,
    variant_type: TensorType,
    tail: TensorValue | None,
    fill: float,
) -> TensorValue:
    """Pads ``value`` along its first axis into ``variant_type``, on the host."""
    count = variant_type.shape[0] - value.shape[0]
    if tail is None:
        tail = ops.broadcast_to(
            ops.constant(fill, value.dtype, device=DeviceRef.CPU()),
            [count, *value.shape[1:]],
        )
    # A kernel inside a branch cannot merge a symbolic dim with its neighbors,
    # so the concat runs on flat values.
    flat = ops.concat(
        [ops.reshape(value, [-1]), ops.reshape(tail, [-1])], axis=0
    )
    size: Dim = variant_type.shape[0]
    for dim in variant_type.shape[1:]:
        size = size * dim
    return ops.reshape(ops.rebind(flat, [size]), variant_type.shape)


def _offset_tail(
    offsets: TensorValue, variant: ShapeVariant, padding: RaggedPadding
) -> TensorValue:
    """Returns the row offsets of the variant's pad rows."""
    v_rows = _rows_of(variant, padding)
    per_row = _tokens_of(variant, padding) // v_rows
    count = v_rows + 1 - offsets.shape[0]
    steps = ops.constant(
        (np.arange(1, v_rows + 1) * per_row).astype(offsets.dtype.to_numpy()),
        offsets.dtype,
        device=DeviceRef.CPU(),
    )
    steps = ops.slice_tensor(steps, [(slice(0, TensorValue(count)), count)])
    last = ops.slice_tensor(offsets, [slice(-1, None)])
    return last + steps


def _narrow(value: Value[Any], variant_type: Type[Any]) -> Value[Any]:
    if isinstance(variant_type, TensorType) and value.type != variant_type:
        return value.tensor.rebind(variant_type.shape)
    return value


def _pad_inputs(
    inputs: Sequence[Value[Any]],
    variant: ShapeVariant,
    padding: RaggedPadding,
) -> list[Value[Any]]:
    padded_inputs = padding.padded()
    out: list[Value[Any]] = []
    for index, (value, variant_type) in enumerate(
        zip(inputs, variant.input_types, strict=True)
    ):
        if index not in padded_inputs:
            out.append(_narrow(value, variant_type))
            continue
        assert isinstance(variant_type, TensorType)
        tail = (
            _offset_tail(value.tensor, variant, padding)
            if index in (padding.row_offsets, *padding.row_offsets_copies)
            else None
        )
        padded = _pad_first_axis(
            value.tensor, variant_type, tail, padding.fills.get(index, 0)
        )
        if variant_type.device != DeviceRef.CPU():
            padded = ops.transfer_to(padded, variant_type.device)
        out.append(padded)
    return out


def _trim(
    leaves: list[Value[Any]],
    variant: ShapeVariant,
    padding: RaggedPadding,
    rows: Dim,
) -> None:
    """Cuts the variant's ``trim_outputs`` back to the step's rows."""
    v_rows = _rows_of(variant, padding)
    for i, per_row in padding.trim_outputs.items():
        out = leaves[i].tensor if i < len(leaves) else None
        if out is None or not out.shape or out.shape[0] != v_rows * per_row:
            raise ValueError(
                f"Output {i} of the {v_rows}-row variant has shape"
                f" {None if out is None else out.shape}; trimming it needs a"
                f" first axis of {v_rows * per_row}, {per_row} per row"
            )
        size = rows * per_row
        leaves[i] = ops.slice_tensor(
            out, [(slice(0, TensorValue(size)), size), ...]
        )


def _refuse(
    offsets: TensorValue, out_types: Sequence[Type[Any]]
) -> list[Value[Any]]:
    """Returns outputs that fail at run time with ``REFUSAL_MESSAGE``.

    Row offsets always hold at least one entry, so rebinding them to an
    empty shape fails its run-time shape check. The outputs depend on it, so
    the check is not removed.
    """
    empty = ops.rebind(offsets, [0], message=REFUSAL_MESSAGE)
    zero = ops.sum(ops.cast(empty, DType.float32), axis=0)
    outs: list[Value[Any]] = []
    for out_type in out_types:
        assert isinstance(out_type, TensorType)
        dep = ops.reshape(ops.cast(zero, out_type.dtype), [])
        dep = ops.transfer_to(dep, out_type.device)
        outs.append(ops.broadcast_to(dep, out_type.shape))
    return outs


def dispatch_shapes(
    inputs: Sequence[Value[Any]],
    variants: Sequence[ShapeVariant],
    padding: RaggedPadding | None = None,
    fallback: ShapeVariant | None = None,
) -> GraphOutputs:
    """Runs the variant the inputs match, in the graph being built.

    The body of ``trace_shape_dispatch``, for a caller that builds its own
    graph, such as a ModuleV3 module compiled from a graph spec, where
    ``trace_shape_dispatch`` cannot create the graph. ``inputs`` take the
    types ``dispatch_input_types`` returns.

    Returns:
        The outputs, in the tree the variants' ``forward`` returns.

    Raises:
        ValueError: If the variants differ in more than static dims, two take
            the same shapes, two return their outputs in different
            structures, or ``padding`` cannot pad a step into them.
            This includes when a variant is not ``fallback``
            with some symbolic dims made static,
            or ``fallback`` and ``padding`` are both set.
    """
    if fallback is not None:
        varying = _check_fallback(variants, padding, fallback)
    else:
        _, varying = _join_input_types(variants)
    if padding is not None:
        variants = _check_padding(variants, varying, padding)
    canonical = None if padding is None else _canonical_offsets(inputs, padding)
    treedefs: list[tree.TreeDef] = []
    out_types: list[Type[Any]] = []

    def run(variant: ShapeVariant) -> list[Value[Any]]:
        with variant.context():
            if padding is None:
                narrowed = [
                    _narrow(value, variant_type)
                    for value, variant_type in zip(
                        inputs, variant.input_types, strict=True
                    )
                ]
            else:
                narrowed = _pad_inputs(inputs, variant, padding)
            leaves, treedef = tree.flatten(variant.forward(*narrowed))
        # ops.cond checks only the leaf types, so outputs in another
        # structure would be read as the first variant's.
        if treedefs and treedef != treedefs[0]:
            raise ValueError(
                f"Variant {len(treedefs)} returns its outputs in a"
                " different structure than variant 0"
            )
        treedefs.append(treedef)
        if padding is not None:
            rows = inputs[padding.row_offsets].tensor.shape[0] - 1
            _trim(leaves, variant, padding, rows)
        if not out_types:
            out_types.extend(leaf.type for leaf in leaves)
        elif fallback is not None:
            # The fallback traced first, so a variant takes its outputs' types.
            leaves = [
                _narrow(leaf, out_type)
                for leaf, out_type in zip(leaves, out_types, strict=True)
            ]
        return leaves

    def dispatch(remaining: Sequence[ShapeVariant]) -> Sequence[Value[Any]]:
        if fallback is not None:
            if not remaining:
                return run(fallback)
            # The then branch traces first,
            # so the fallback in the innermost one traces before every variant.
            return ops.cond(
                ops.logical_not(_matches(inputs, remaining[0], varying)),
                None,
                lambda: dispatch(remaining[1:]),
                lambda: run(remaining[0]),
            )
        if not remaining:
            assert padding is not None
            return _refuse(inputs[padding.row_offsets].tensor, out_types)
        if padding is None and len(remaining) == 1:
            return run(remaining[0])
        fits = (
            _matches(inputs, remaining[0], varying)
            if padding is None or canonical is None
            else _fits(inputs, remaining[0], padding, varying, canonical)
        )
        return ops.cond(
            fits,
            None,
            lambda: run(remaining[0]),
            lambda: dispatch(remaining[1:]),
        )

    results = dispatch(variants)
    return tree.unflatten(treedefs[0], iter(results))


def trace_shape_dispatch(
    name: str,
    variants: Sequence[ShapeVariant],
    module: Module | None = None,
    padding: RaggedPadding | None = None,
    fallback: ShapeVariant | None = None,
) -> Graph:
    """Traces one graph that runs the variant matching its input shapes.

    The graph takes inputs every variant fits: a dim the variants disagree on
    is symbolic. It runs the first variant whose static dims match the
    inputs, in an ``mo.if`` per variant, so each variant keeps static
    shapes and all of them share one set of weights. The compiler runs a
    weight transform that every variant makes once, ahead of the branches.
    Inputs that match no variant run the last one, whose shape assertions
    then fail. With ``padding``, the graph instead pads the inputs into a
    variant that holds them, and fails with ``REFUSAL_MESSAGE`` when none
    does.
    With ``fallback``, the graph takes the fallback's input types
    and runs the fallback on inputs that match no variant.

    Args:
        name: The graph's name.
        variants: The variants, each with static shapes where they differ.
            Every variant returns its outputs in the same structure, with
            the same types.
        module: The MLIR module to add the graph to. Defaults to a new
            module.
        padding: Pads an unpadded ragged step on the host instead of
            requiring exact shapes. See ``RaggedPadding``.
        fallback: Runs the steps that match no variant,
            with symbolic dims where the variants pin static ones.
            Each variant's outputs take the fallback's output types.

    Returns:
        The traced graph.

    Raises:
        ValueError: If the variants differ in more than static dims, two take
            the same shapes, two return their outputs in different
            structures, or ``padding`` cannot pad a step into them.
            This includes when a variant is not ``fallback``
            with some symbolic dims made static,
            or ``fallback`` and ``padding`` are both set.
    """
    return Graph(
        name,
        lambda *inputs: dispatch_shapes(inputs, variants, padding, fallback),
        input_types=dispatch_input_types(variants, padding, fallback),
        module=module,
    )
