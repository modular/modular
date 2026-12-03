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
"""Lowering for Einstein summation over MAX tensors."""

import re
from collections import Counter
from dataclasses import dataclass
from itertools import chain
from math import prod

from max.driver import CPU
from max.dtype import DType
from max.graph import DeviceRef, Graph, TensorType
from max.graph.dim import Dim, StaticDim
from max.tensor.tensor import Tensor

from .spmd_ops import cond, gather, logical_or, rebind, where

_Label = str | int
_Axes = tuple[_Label, ...]
_Groups = tuple[_Axes, ...]


def _parse_term(text: str) -> tuple[str, ...]:
    if re.fullmatch(r"(?:[a-zA-Z]|\.\.\.| )*", text) is None:
        raise ValueError("einsum: expected ASCII subscripts or an ellipsis")
    labels = tuple(re.findall(r"[a-zA-Z]|\.\.\.", text))
    if labels.count("...") > 1:
        raise ValueError("einsum: more than one ellipsis in a term")
    return labels


def _parse_equation(
    equation: str, ranks: tuple[int, ...]
) -> tuple[tuple[_Axes, ...], _Axes]:
    inputs, arrow, output = equation.partition("->")
    terms = tuple(_parse_term(term) for term in inputs.split(","))
    if len(terms) != len(ranks):
        raise ValueError("einsum: equation and operand counts differ")

    widths = []
    for term, rank in zip(terms, ranks, strict=True):
        explicit = len(term) - ("..." in term)
        width = rank - explicit
        if width < 0 or (width != 0 and "..." not in term):
            raise ValueError("einsum: subscripts do not match operand rank")
        widths.append(width)
    max_width = max(widths)

    def expand(term: tuple[str, ...], width: int) -> _Axes:
        axes: list[_Label] = []
        for label in term:
            if label == "...":
                axes.extend(range(max_width - width, max_width))
            else:
                axes.append(label)
        return tuple(axes)

    operands = tuple(
        expand(term, width) for term, width in zip(terms, widths, strict=True)
    )
    counts = Counter(chain.from_iterable(operands))
    if arrow:
        result = expand(_parse_term(output), max_width)
        if len(set(result)) != len(result):
            raise ValueError("einsum: duplicate output label")
        if not set(result) <= counts.keys():
            raise ValueError(
                "einsum: output label does not appear in an operand"
            )
    else:
        result = (
            *range(max_width),
            *sorted(
                label
                for label, count in counts.items()
                if isinstance(label, str) and count == 1
            ),
        )
    return operands, result


@dataclass(frozen=True)
class _Plan:
    extents: dict[_Label, Dim]
    output: _Axes
    input_axes: tuple[_Axes, ...]
    active_axes: tuple[_Axes, ...]
    batch: _Axes
    rows: _Axes
    columns: _Axes
    contraction: _Axes


def _label_name(label: _Label) -> str:
    return (
        f"label {label!r}"
        if isinstance(label, str)
        else f"ellipsis axis {label}"
    )


def _diagonal_extent(label: _Label, sizes: list[Dim]) -> Dim:
    static = {size for size in sizes if isinstance(size, StaticDim)}
    if len(static) > 1:
        raise ValueError(
            f"einsum: unequal diagonal extents for {_label_name(label)}"
        )
    return next(iter(static), sizes[0])


def _take_diagonals(
    value: Tensor, axes: _Axes, extents: dict[_Label, Dim]
) -> Tensor:
    if len(axes) == len(extents):
        return value

    layout = list(axes)
    for label, extent in extents.items():
        matching = [i for i, axis in enumerate(layout) if axis == label]
        if len(matching) == 1:
            continue
        shape = list(value.shape)
        checked = [
            extent if axis == label else size
            for axis, size in zip(layout, shape, strict=True)
        ]
        if shape != checked:
            value = rebind(
                value,
                checked,
                f"einsum: unequal diagonal extents for {_label_name(label)}",
            )

        others = [i for i, axis in enumerate(layout) if axis != label]
        prefix = tuple(value.shape[i] for i in others)
        value = _reshape(
            _permute(value, [*others, *matching]),
            (*prefix, prod((extent for _ in matching), start=Dim(1))),
        )
        # After packing the repeated axes, the diagonal is equally spaced in
        # the flattened dimension, with stride 1 + n + ... + n**(count - 1).
        stride = Dim(1)
        for _ in matching[1:]:
            stride = stride * extent + 1
        from_zero = Tensor.arange(
            0, extent, dtype=DType.int64, device=value.device
        )
        indices = from_zero * Tensor.from_dim(stride).to(value.device)
        value = gather(value, indices, axis=len(others))
        layout = [*(layout[i] for i in others), label]

    return _permute(value, [layout.index(label) for label in extents])


def _broadcast_extent(label: _Label, sizes: list[Dim]) -> Dim:
    static = {
        size for size in sizes if isinstance(size, StaticDim) and size != 1
    }
    if len(static) > 1:
        raise ValueError(
            f"einsum: incompatible extents for {_label_name(label)}"
        )
    if static:
        return next(iter(static))
    dynamic = list(dict.fromkeys(size for size in sizes if size != 1))
    if len(dynamic) <= 1:
        return dynamic[0] if dynamic else Dim(1)

    # The chosen extent is the first non-singleton, which can be zero.
    size = Tensor.from_dim(dynamic[0])
    for extent in dynamic[1:]:
        size = where(size == 1, Tensor.from_dim(extent), size)
    return _runtime_dim(size)


def _runtime_dim(size: Tensor) -> Dim:
    graph = Graph.current
    while True:
        ordinal = graph._allocate_data_dependent_ordinal()
        name = f"_einsum_broadcast_{ordinal}"
        if name not in graph._params:
            break
    return Tensor.arange(
        0, size, out_dim=name, dtype=DType.int64, device=CPU()
    ).shape[0]


def _expand_dynamic_axis(
    value: Tensor, axis: int, label: _Label, target: Dim
) -> Tensor:
    source = value.shape[axis]
    if isinstance(source, StaticDim) or source == target:
        return value

    source_size = Tensor.from_dim(source)
    singleton = source_size == 1
    # A non-singleton must have the target extent. Keep the check on the
    # gather's input so the gather cannot run on an incompatible shape.
    checked = list(value.shape)
    checked[axis] = _runtime_dim(
        where(singleton, source_size, Tensor.from_dim(target))
    )
    value = rebind(
        value, checked, f"einsum: incompatible extents for {_label_name(label)}"
    )
    indices = Tensor.arange(0, target, dtype=DType.int64, device=CPU())
    indices = where(singleton, 0, indices)
    return gather(value, indices.to(value.device), axis=axis)


def _plan_step(
    output: _Axes, axes_list: tuple[_Axes, ...], operands: tuple[Tensor, ...]
) -> _Plan:
    extents: dict[_Label, Dim] = {}
    active_axes = []
    for axes, value in zip(axes_list, operands, strict=True):
        active_axes.append(
            tuple(
                label
                for label, size in zip(axes, value.shape, strict=True)
                if size != 1
            )
        )
        for label, size in zip(axes, value.shape, strict=True):
            if label not in extents or extents[label] == 1:
                extents[label] = size

    lhs = active_axes[0]
    rhs = active_axes[1] if len(active_axes) == 2 else ()
    return _Plan(
        extents,
        output,
        axes_list,
        tuple(active_axes),
        tuple(label for label in output if label in lhs and label in rhs),
        tuple(label for label in output if label in lhs and label not in rhs),
        tuple(label for label in output if label in rhs and label not in lhs),
        tuple(label for label in lhs if label in rhs and label not in output),
    )


def _reshape(value: Tensor, shape: tuple[Dim, ...]) -> Tensor:
    return value if tuple(value.shape) == shape else value.reshape(shape)


def _permute(value: Tensor, order: list[int]) -> Tensor:
    return value if order == list(range(len(order))) else value.permute(order)


def _flatten(groups: _Groups) -> _Axes:
    return tuple(chain.from_iterable(groups))


def _group_order(layout: _Axes, groups: _Groups) -> list[int] | None:
    """Finds contiguous groups that can be collapsed before permuting."""
    heads = {group[0]: index for index, group in enumerate(groups) if group}
    order = [heads[label] for label in layout if label in heads]
    order.extend(index for index, group in enumerate(groups) if not group)
    return (
        order
        if _flatten(tuple(groups[index] for index in order)) == layout
        else None
    )


def _pack(
    value: Tensor, layout: _Axes, groups: _Groups, extents: dict[_Label, Dim]
) -> Tensor:
    sizes = tuple(
        prod((extents[label] for label in group), start=Dim(1))
        for group in groups
    )
    if (order := _group_order(layout, groups)) is not None:
        packed = _reshape(value, tuple(sizes[index] for index in order))
        return _permute(
            packed, [order.index(index) for index in range(len(groups))]
        )
    return _reshape(
        _permute(value, [layout.index(label) for label in _flatten(groups)]),
        sizes,
    )


def _contract(plan: _Plan, operands: tuple[Tensor, ...]) -> Tensor:
    output = tuple(label for label in plan.output if plan.extents[label] != 1)
    shape = tuple(plan.extents[label] for label in plan.output)
    needed = set(output + plan.contraction)
    values = []
    layouts = []
    for value, axes, active in zip(
        operands, plan.input_axes, plan.active_axes, strict=True
    ):
        for axis, label in enumerate(axes):
            if label in active and label not in needed:
                value = value.sum(axis=axis)
        layout = tuple(label for label in active if label in needed)
        values.append(
            _reshape(value, tuple(plan.extents[label] for label in layout))
        )
        layouts.append(layout)

    if len(values) == 1:
        result = _permute(
            values[0], [layouts[0].index(label) for label in output]
        )
    elif not plan.contraction:
        aligned = []
        for value, layout in zip(values, layouts, strict=True):
            value = _permute(
                value,
                [layout.index(label) for label in output if label in layout],
            )
            padded = tuple(
                plan.extents[label] if label in layout else Dim(1)
                for label in output
            )
            aligned.append(_reshape(value, padded))
        result = aligned[0] * aligned[1]
    else:
        batch = (plan.batch,) if plan.batch else ()
        lhs = _pack(
            values[0],
            layouts[0],
            (*batch, plan.rows, plan.contraction),
            plan.extents,
        )
        rhs = _pack(
            values[1],
            layouts[1],
            (*batch, plan.contraction, plan.columns),
            plan.extents,
        )
        result = lhs @ rhs
        groups = (*batch, plan.rows, plan.columns)
        if (order := _group_order(output, groups)) is not None:
            result = _permute(result, order)
        else:
            layout = _flatten(groups)
            result = _reshape(
                result, tuple(plan.extents[label] for label in layout)
            )
            result = _permute(result, [layout.index(label) for label in output])
    return _reshape(result, shape)


def _execute_step(
    output: _Axes, axes: tuple[_Axes, ...], operands: tuple[Tensor, ...]
) -> Tensor:
    plan = _plan_step(output, axes, operands)
    first = operands[0]
    output_shape = tuple(plan.extents[label] for label in output)
    reduced = tuple(
        extent for label, extent in plan.extents.items() if label not in output
    )

    def zero() -> Tensor:
        return Tensor.zeros(
            output_shape, dtype=first.dtype, device=first.device
        )

    if 0 in reduced or 0 in output_shape:
        return zero()
    symbolic = [
        extent for extent in reduced if not isinstance(extent, StaticDim)
    ]
    if not symbolic:
        return _contract(plan, operands)

    predicate = Tensor.from_dim(symbolic[0]) == 0
    for extent in symbolic[1:]:
        predicate = logical_or(predicate, Tensor.from_dim(extent) == 0)
    out_type = TensorType(
        first.dtype, output_shape, DeviceRef.from_device(first.device)
    )
    (result,) = cond(
        predicate, [out_type], zero, lambda: _contract(plan, operands)
    )
    return result


def einsum(equation: str, *operands: Tensor) -> Tensor:
    """Evaluates an Einstein summation equation.

    Input labels name tensor axes. Repeating a label within an operand
    selects its diagonal. Across operands, axes with the same label
    broadcast. Labels omitted from the output are summed, including
    ellipsis dimensions when the output omits the ellipsis. Empty sums
    return zero.

    Args:
        equation: Comma-separated input labels with an optional output
            after ``->``. By default, the output starts with any ellipsis
            dimensions, followed by labels that occur once in sorted order.
        operands: Tensors on the same device with the same floating-point
            dtype.

    Returns:
        The evaluated contraction.

    Raises:
        ValueError: If the equation is invalid or the operands are
            incompatible.
    """
    if not operands:
        raise ValueError("einsum: expected at least one operand")
    if any(value.is_distributed for value in operands):
        raise ValueError("einsum: expected single-device operands")
    first = operands[0]
    if not first.dtype.is_float() or any(
        value.dtype != first.dtype or value.device != first.device
        for value in operands
    ):
        raise ValueError(
            "einsum: operands must share a floating-point dtype and device"
        )

    input_axes, output = _parse_equation(
        equation, tuple(len(value.shape) for value in operands)
    )
    input_extents = []
    all_sizes: dict[_Label, list[Dim]] = {}
    for value, axes in zip(operands, input_axes, strict=True):
        sizes: dict[_Label, list[Dim]] = {}
        for label, size in zip(axes, value.shape, strict=True):
            sizes.setdefault(label, []).append(size)
        extents = {
            label: _diagonal_extent(label, repeated)
            for label, repeated in sizes.items()
        }
        input_extents.append(extents)
        for label, extent in extents.items():
            all_sizes.setdefault(label, []).append(extent)

    targets = {
        label: _broadcast_extent(label, sizes)
        for label, sizes in all_sizes.items()
    }
    normalized = []
    for value, axes, extents in zip(
        operands, input_axes, input_extents, strict=True
    ):
        value = _take_diagonals(value, axes, extents)
        for axis, label in enumerate(extents):
            value = _expand_dynamic_axis(value, axis, label, targets[label])
        normalized.append(value)

    layouts = tuple(tuple(extents) for extents in input_extents)
    if len(normalized) <= 2:
        return _execute_step(output, layouts, tuple(normalized))

    remaining = Counter(chain.from_iterable(layouts[1:]))
    result = normalized[0]
    layout = layouts[0]
    for i, (rhs, rhs_axes) in enumerate(
        zip(normalized[1:], layouts[1:], strict=True), 1
    ):
        remaining.subtract(rhs_axes)
        # A contracted label can disappear only after its last use.
        step_output = (
            output
            if i == len(normalized) - 1
            else tuple(
                label
                for label in dict.fromkeys(layout + rhs_axes)
                if label in output or remaining[label] > 0
            )
        )
        result = _execute_step(step_output, (layout, rhs_axes), (result, rhs))
        layout = step_output
    return result
