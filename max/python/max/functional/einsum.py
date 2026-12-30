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

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Container, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from itertools import chain, combinations
from math import prod

from max.dtype import DType
from max.graph import Shape
from max.graph.dim import Dim
from max.tensor.tensor import Tensor

from .spmd_ops import gather

Label = str | int
flatten = chain.from_iterable


class Axes(list[Label]):
    """Distinct labels for a tensor's axes, in axis order.

    The set operators keep this list's order: ``&`` and ``-`` filter it, and
    ``|`` appends the labels of the other operand that it lacks.
    """

    def __init__(self, labels: Iterable[Label] = ()) -> None:
        super().__init__(labels)
        if len(set(self)) != len(self):
            raise ValueError(f"einsum: repeated labels in {list(self)}")

    def __and__(self, other: Container[Label]) -> Axes:
        return Axes(label for label in self if label in other)

    def __sub__(self, other: Container[Label]) -> Axes:
        return Axes(label for label in self if label not in other)

    def __or__(self, other: Iterable[Label]) -> Axes:
        return Axes(dict.fromkeys(chain(self, other)))

    def positions(self, labels: Iterable[Label]) -> list[int]:
        """Returns the axis index of each of ``labels``."""
        return [self.index(label) for label in labels]

    def shape(self, dims: Mapping[Label, Dim]) -> Shape:
        """Returns the dims of these labels, in order."""
        return Shape(dims[label] for label in self)


Groups = tuple[Axes, ...]


@dataclass(frozen=True)
class Operand:
    """A tensor with one distinct label per axis.

    Diagonals are already taken, so each label names exactly one axis. The
    label set arithmetic of the contraction depends on this.
    """

    value: Tensor
    axes: Axes

    @cached_property
    def dims(self) -> dict[Label, Dim]:
        """Maps each label to the dim of its axis."""
        return dict(zip(self.axes, self.value.shape, strict=True))

    def transpose(self, labels: Iterable[Label]) -> Tensor:
        """Returns the value with its axes permuted into ``labels`` order."""
        return self.value.permute(self.axes.positions(labels))

    def aligned(self, labels: Axes) -> Tensor:
        """Returns the value in ``labels`` order.

        Each label the operand lacks gets an axis of size 1.
        """
        return self.transpose(labels & self.axes).reshape(
            Shape(self.dims.get(label, Dim(1)) for label in labels)
        )

    def squeeze(self) -> Operand:
        """Returns the operand without the axes whose dim is a static 1.

        A dropped axis broadcasts in a product, and a label that is 1 in every
        operand comes back as a 1 in the output shape.
        """
        axes = Axes(label for label in self.axes if self.dims[label] != 1)
        if len(axes) == len(self.axes):
            return self
        return Operand(self.value.reshape(axes.shape(self.dims)), axes)

    def sum_except(self, kept: Container[Label]) -> Operand:
        """Returns the operand summed over every axis not labeled in ``kept``."""
        axes = self.axes & kept
        if len(axes) == len(self.axes):
            return self
        value = self.value
        for axis, label in enumerate(self.axes):
            if label not in kept:
                value = value.sum(axis=axis)
        return Operand(value.reshape(axes.shape(self.dims)), axes)


def einsum(equation: str, *operands: Tensor) -> Tensor:
    """Evaluates an Einstein summation equation.

    Input labels name tensor axes. Repeating a label within an operand
    selects its diagonal. Every axis with a given label must have the same
    dim, except that a static dim of 1 broadcasts across operands. Symbolic
    dims match only when they are the same symbol; rebind an operand first
    to relate different ones. Labels omitted from the output are summed,
    including ellipsis dimensions when the output omits the ellipsis. Empty
    sums return zero.

    Args:
        equation: Comma-separated input labels with an optional output
            after ``->``. By default, the output starts with any ellipsis
            dimensions, followed by labels that occur once in sorted order.
        operands: Tensors with the same dtype, on the same device.

    Returns:
        The evaluated contraction.

    Raises:
        ValueError: If the equation is invalid or the operands are
            incompatible.
    """
    _check_operands(operands)
    _check_syntax(equation, len(operands))
    ranks = [value.rank for value in operands]
    terms, output = _equation_labels(equation, ranks)
    _check_labels(terms, output, ranks)
    _check_dims(terms, operands)
    normalized = [
        _take_diagonals(value, labels).squeeze()
        for value, labels in zip(operands, terms, strict=True)
    ]
    return _contract(normalized, Axes(output))


def _check_operands(operands: Sequence[Tensor]) -> None:
    """Checks that there is at least one operand and all share a dtype."""
    if not operands:
        raise ValueError("einsum: expected at least one operand")
    # `*` promotes mixed dtypes but `@` rejects them, so without this check
    # the result would depend on whether the equation contracts.
    if len({value.dtype for value in operands}) != 1:
        raise ValueError("einsum: operands must share a dtype")


def _check_syntax(equation: str, operand_count: int) -> None:
    """Checks that the equation parses, with one term per operand."""
    inputs_text, _, output_text = equation.partition("->")
    inputs = inputs_text.split(",")
    for text in [*inputs, output_text]:
        if re.fullmatch(r"(?:[a-zA-Z]|\.\.\.| )*", text) is None:
            raise ValueError("einsum: expected ASCII subscripts or an ellipsis")
        if text.count("...") > 1:
            raise ValueError("einsum: more than one ellipsis in a term")
    if len(inputs) != operand_count:
        raise ValueError("einsum: equation and operand counts differ")


def _check_labels(
    terms: Sequence[Sequence[Label]],
    output: Sequence[Label],
    ranks: Sequence[int],
) -> None:
    """Checks term lengths against ranks and output labels against inputs."""
    if any(
        len(labels) != rank for labels, rank in zip(terms, ranks, strict=True)
    ):
        raise ValueError("einsum: subscripts do not match operand rank")
    if len(set(output)) != len(output):
        raise ValueError("einsum: duplicate output label")
    if not set(output) <= set(flatten(terms)):
        raise ValueError("einsum: output label does not appear in an operand")


def _check_dims(
    terms: Sequence[Sequence[Label]], operands: Sequence[Tensor]
) -> None:
    """Checks that every axis with a given label has the same dim.

    A static 1 broadcasts across operands, but not within a diagonal.
    """
    for term, value in zip(terms, operands, strict=True):
        dim_values = _unique_values(zip(term, value.shape, strict=True))
        if any(len(unique) > 1 for unique in dim_values.values()):
            raise ValueError(
                f"einsum: mismatched diagonal in {term=}, operand={value.type}"
            )

    all_dims = flatten(value.shape for value in operands)
    dim_values = _unique_values(zip(flatten(terms), all_dims, strict=True))
    for label, unique in dim_values.items():
        if len(unique - {Dim(1)}) > 1:
            raise ValueError(f"einsum: mismatched dims for {label=}")


def _equation_labels(
    equation: str, ranks: Sequence[int]
) -> tuple[list[tuple[Label, ...]], tuple[Label, ...]]:
    """Returns each operand's labels and the output labels.

    Expects an equation that passed :func:`_check_syntax`.
    """
    inputs_text, arrow, output_text = equation.replace(" ", "").partition("->")
    # No arrow has an implicit output of "...{unique}", where `unique` is each
    # label appearing exactly once in the input, sorted lexicographically.
    if not arrow:
        counts = Counter(filter(str.isalpha, inputs_text))
        once = sorted(letter for letter, count in counts.items() if count == 1)
        output_text = "..." + "".join(once)

    inputs = inputs_text.split(",")
    terms = [
        _term_labels(text, rank)
        for text, rank in zip(inputs, ranks, strict=True)
    ]
    widest = len({label for label in flatten(terms) if isinstance(label, int)})
    output_rank = len(output_text.replace("...", "")) + widest
    return terms, _term_labels(output_text, output_rank)


def _term_labels(text: str, rank: int) -> tuple[Label, ...]:
    """Returns a term's labels, numbering its ellipsis axes from the right."""
    before, ellipsis, after = text.partition("...")
    ellipsis_rank = rank - len(before) - len(after)
    ellipsis_labels = range(-ellipsis_rank, 0) if ellipsis else ()
    return (*before, *ellipsis_labels, *after)


def _take_diagonals(value: Tensor, labels: Sequence[Label]) -> Operand:
    """Returns ``value`` with one axis per distinct label.

    Each repeated label's diagonal becomes one axis, after the other axes.
    """
    if (repeat := _first_repeat(labels)) is None:
        return Operand(value, Axes(labels))
    axis_1, axis_2 = repeat
    # Like the value, drop the two axes and append their diagonal.
    updated_labels = [
        *(label for i, label in enumerate(labels) if i not in repeat),
        labels[axis_1],
    ]
    return _take_diagonals(diagonal(value, axis_1, axis_2), updated_labels)


def _first_repeat(labels: Sequence[Label]) -> tuple[int, int] | None:
    """Returns the first two axes that share a label, if any."""
    pairs = combinations(range(len(labels)), 2)
    return next(((i, j) for i, j in pairs if labels[i] == labels[j]), None)


def diagonal(x: Tensor, axis_1: int, axis_2: int) -> Tensor:
    """Returns the diagonal of ``x`` over two axes, as its last axis.

    Both axes must have the same dim. Like :func:`numpy.diagonal`, the result
    drops the two axes and appends one axis of that dim.
    """
    dim = x.shape[axis_1]
    moved = x.permute(
        sorted(range(x.rank), key=lambda axis: axis in (axis_1, axis_2))
    )
    flat = moved.reshape([*moved.shape[:-2], dim * dim])
    # In the flattened axes, the diagonal is every (dim + 1)th element.
    indices = Tensor.arange(
        0, dim * dim, dim + 1, out_dim=dim, dtype=DType.int64, device=x.device
    )
    return gather(flat, indices, axis=-1)


def _contract(operands: Sequence[Operand], output: Axes) -> Tensor:
    """Contracts the operands left to right into ``output``'s axes."""
    result, *rest = operands
    live_labels = Counter([*output, *flatten(operand.axes for operand in rest)])
    for operand in rest:
        live_labels -= Counter(operand.axes)
        # A contracted label can disappear only after its last use.
        result = _contract_pair(result, operand, Axes(live_labels))
    return result.sum_except(output).aligned(output)


def _contract_pair(lhs: Operand, rhs: Operand, live_labels: Axes) -> Operand:
    """Multiplies two operands, summing the labels not in ``live_labels``."""
    # A label in only one operand that no later step needs is summed first.
    lhs = lhs.sum_except(live_labels | rhs.axes)
    rhs = rhs.sum_except(live_labels | lhs.axes)

    shared_axes = lhs.axes & rhs.axes
    reduce_axes = shared_axes - live_labels
    if not reduce_axes:
        return _broadcast_multiply(lhs, rhs)
    batch_axes = shared_axes & live_labels
    rows = lhs.axes - rhs.axes
    columns = rhs.axes - lhs.axes
    axes = batch_axes | rows | columns

    lhs_matrix = _flatten_groups(lhs, (batch_axes, rows, reduce_axes))
    rhs_matrix = _flatten_groups(rhs, (batch_axes, reduce_axes, columns))
    product = lhs_matrix @ rhs_matrix

    return Operand(product.reshape(axes.shape(lhs.dims | rhs.dims)), axes)


def _flatten_groups(operand: Operand, groups: Groups) -> Tensor:
    """Returns ``operand`` reshaped to one axis per group, in group order."""
    sizes = Shape(
        _dim_product(operand.dims[label] for label in group) for group in groups
    )
    return operand.transpose(flatten(groups)).reshape(sizes)


def _broadcast_multiply(lhs: Operand, rhs: Operand) -> Operand:
    """Multiplies two operands elementwise over the union of their axes."""
    axes = lhs.axes | rhs.axes
    return Operand(lhs.aligned(axes) * rhs.aligned(axes), axes)


def _dim_product(dims: Iterable[Dim]) -> Dim:
    """Returns the dim of one axis that holds axes of ``dims`` flattened."""
    return prod(dims, start=Dim(1))


def _unique_values(pairs: Iterable[tuple[Label, Dim]]) -> dict[Label, set[Dim]]:
    """Collects the distinct values for each key."""
    unique: defaultdict[Label, set[Dim]] = defaultdict(set)
    for key, value in pairs:
        unique[key].add(value)
    return unique
