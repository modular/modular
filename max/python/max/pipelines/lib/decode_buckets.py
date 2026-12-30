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
"""Runs a decoder with static shapes on the decode steps of batch buckets."""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from typing import Any

from max import tree
from max.graph import (
    BufferValue,
    SymbolicDim,
    TensorType,
    TensorValue,
    Type,
    Value,
)
from max.nn import Module
from max.tensor import Tensor
from max.tensor.sharding import DeviceMapping

from .shape_dispatch import ShapeVariant, dispatch_shapes, pin_static_dims

__all__ = ["DecodeBuckets", "default_decode_buckets"]

# TODO(HWONB-1530): Raise this once the buckets share one decoder body.
_MAX_DEFAULT_BUCKET = 4
"""The largest batch size that gets a decode bucket by default."""


def default_decode_buckets(max_batch_size: int) -> list[int]:
    """Returns the decode buckets of batches of at most ``max_batch_size``.

    Every batch size up to 4 gets a bucket,
    and larger batches run the symbolic graph,
    since each bucket compiles another decoder.

    Args:
        max_batch_size: The largest batch the pipeline runs.

    Returns:
        The bucket sizes, in increasing order.
    """
    return list(range(1, min(max_batch_size, _MAX_DEFAULT_BUCKET) + 1))


def _decode_step_dims(
    input_types: Sequence[Type[Any]], rows: int
) -> dict[str, int]:
    """Returns the static size of each dim a decode step of ``rows`` pins.

    The step has one token in each row, and each KV batch dim is its rows.
    """
    declared = {
        dim.name
        for input_type in input_types
        if isinstance(input_type, TensorType)
        for dim in input_type.shape
        if isinstance(dim, SymbolicDim)
    }
    pins = {"total_seq_len": rows, "input_row_offsets_len": rows + 1}
    pins |= {name: rows for name in declared if name.endswith("batch_size")}
    return {name: size for name, size in pins.items() if name in declared}


class DecodeBuckets(Module[..., Any]):
    """Runs a decoder graph with static shapes on the decode steps of buckets.

    A step of one token in each row, with a bucket's rows,
    runs a variant whose token, row offset, and KV batch dims are static.
    Every other step runs the graph with its symbolic dims.
    It is name-transparent to the graph,
    so the weight names are the graph's own.

    Args:
        graph: The decoder graph, with symbolic token and batch dims.
        buckets: The batch sizes of the static variants.
    """

    def __init__(self, graph: Module[..., Any], buckets: Sequence[int]) -> None:
        super().__init__()
        graph.name_transparent = True
        self.graph = graph
        self.buckets = tuple(buckets)

    def forward(self, *inputs: Any) -> Any:
        """Runs the graph in the branch the step's shapes select."""
        leaves, in_def = tree.flatten(inputs)
        values = [value for leaf in leaves for value in leaf.graph_values]
        types = [value.type for value in values]
        # The weights enter the graph ahead of the branches,
        # so every branch reads the same values.
        for _, weight in self.graph.parameters:
            weight.graph_values  # noqa: B018
        # Unlike `descendants`, this also finds modules in a dict or list.
        modules = list(tree.nodes(self.graph, Module, shared=True).values())
        state = [dict(vars(module)) for module in modules]
        out_def: list[tree.TreeDef] = []
        out_layouts: list[tuple[int, DeviceMapping]] = []

        def run(*branch_values: TensorValue | BufferValue) -> list[Value[Any]]:
            shards = iter(branch_values)
            tensors = [
                Tensor.from_shard_values(
                    list(itertools.islice(shards, len(leaf.graph_values))),
                    leaf.mapping,
                )
                for leaf in leaves
            ]
            out_leaves, treedef = tree.flatten(
                self.graph(*tree.unflatten(in_def, tensors))
            )
            # A value a branch caches, such as a RoPE table,
            # is undefined in the other branches,
            # so each starts from the state before them.
            for module, attrs in zip(modules, state, strict=True):
                vars(module).clear()
                vars(module).update(attrs)
            out_def[:] = [treedef]
            out_layouts[:] = [
                (len(leaf.graph_values), leaf.mapping) for leaf in out_leaves
            ]
            return [v for leaf in out_leaves for v in leaf.graph_values]

        variants = [
            ShapeVariant(
                pin_static_dims(types, _decode_step_dims(types, rows)), run
            )
            for rows in self.buckets
        ]
        # TODO(GEX-4782): A step in any branch, the fallback too,
        # runs slower than the same step in a graph of its own.
        outputs = dispatch_shapes(
            values, variants, fallback=ShapeVariant(types, run)
        )
        assert isinstance(outputs, Sequence)
        shard_values: list[TensorValue | BufferValue] = []
        for output in outputs:
            assert isinstance(output, (TensorValue, BufferValue))
            shard_values.append(output)
        results = iter(shard_values)
        return tree.unflatten(
            out_def[0],
            [
                Tensor.from_shard_values(
                    list(itertools.islice(results, count)), mapping
                )
                for count, mapping in out_layouts
            ],
        )
