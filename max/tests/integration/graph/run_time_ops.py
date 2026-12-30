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

"""Builds MO ops whose shape or index operands are graph tensors.

`ops.transpose`, `ops.slice_tensor` and `ops.split` take a permutation, slice
bounds or split sizes as Python ints, which become constants, and no public
op emits `mo.shape_of` or `mo.broadcast_shape`. An imported graph has these
operands as tensors known only at run time, so the tests that cover that case
build the MO ops directly. Each result lives on its input's device.
"""

from __future__ import annotations

from collections.abc import Sequence

from max._core.dialects import builtin, kgen, mo
from max.dtype import DType
from max.graph import Graph, TensorType, TensorValue


def shape_of(x: TensorValue) -> TensorValue:
    """Returns the run-time shape of ``x`` as an int64 tensor."""
    return Graph.current._add_op_generated(
        mo.ShapeOfOp,
        TensorType(DType.int64, [x.rank], device=x.device),
        x,
        kgen.ParamDeclArrayAttr([]),
    )[0].tensor


def broadcast_shape(lhs: TensorValue, rhs: TensorValue) -> TensorValue:
    """Returns the broadcast of two shape tensors of ``lhs``'s dtype."""
    rank = max(int(lhs.shape[0]), int(rhs.shape[0]))
    return Graph.current._add_op_generated(
        mo.BroadcastShapeOp,
        TensorType(lhs.dtype, [rank], device=lhs.device),
        lhs,
        rhs,
        kgen.ParamDeclArrayAttr([]),
    )[0].tensor


def transpose(
    x: TensorValue, perm: TensorValue, out_dims: Sequence[str]
) -> TensorValue:
    """Transposes ``x`` by the permutation tensor ``perm``."""
    return Graph.current._add_op_generated(
        mo.TransposeOp,
        TensorType(x.dtype, list(out_dims), device=x.device),
        x,
        perm,
        kgen.ParamDeclArrayAttr([]),
    )[0].tensor


def slice_tensor(
    x: TensorValue,
    start: TensorValue,
    stop: TensorValue,
    step: TensorValue,
    out_dims: Sequence[str],
) -> TensorValue:
    """Slices ``x`` by per-axis start, stop and step tensors."""
    return Graph.current._add_op_generated(
        mo.SliceOp,
        result=TensorType(x.dtype, list(out_dims), device=x.device),
        input=x,
        start=start,
        stop=stop,
        step=step,
        output_param_decls=kgen.ParamDeclArrayAttr([]),
    )[0].tensor


def split(
    x: TensorValue,
    sizes: TensorValue,
    axis: int,
    out_dims: Sequence[Sequence[str]],
) -> list[TensorValue]:
    """Splits ``x`` along ``axis`` by the sizes tensor ``sizes``, one result
    per entry of ``out_dims``."""
    return [
        result.tensor
        for result in Graph.current._add_op_generated(
            mo.SplitOp,
            results=[
                TensorType(x.dtype, list(dims), device=x.device)
                for dims in out_dims
            ],
            input=x,
            split_sizes=sizes,
            axis=builtin.IntegerAttr(builtin.IndexType(), axis),
            output_param_decls=kgen.ParamDeclArrayAttr([]),
        )
    ]
