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
"""Checks the graph emitted by einsum."""

import pytest
from max import functional as F
from max._core import Block, Operation
from max._core.dialects import mo, rmo
from max.dtype import DType
from max.graph import DeviceRef, Graph, TensorType, Value
from max.graph.dim import DimLike
from max.nn import Module, module_dataclass
from max.tensor import Tensor
from max.tensor.realization_context import ensure_context


@pytest.mark.parametrize(
    ("equation", "shapes", "expected", "primitive", "matmul_shape"),
    [
        ("ij,jk->ik", [[2, 3], [3, 4]], [2, 4], rmo.MatmulOp, [1, 2, 4]),
        (
            "...ij,...jk->...ik",
            [[2, 3, 4, 5], [1, 3, 5, 6]],
            [2, 3, 4, 6],
            rmo.MatmulOp,
            [3, 8, 6],
        ),
        (
            "...ij,...jk",
            [[2, 3, 4], [4, 5]],
            [2, 3, 5],
            rmo.MatmulOp,
            [1, 6, 5],
        ),
        (
            "bmk,bkn->bmn",
            [[2, 3, 4], [1, 4, 5]],
            [2, 3, 5],
            rmo.MatmulOp,
            [1, 6, 5],
        ),
        ("bmk,bn->bmn", [[2, 3, 4], [2, 5]], [2, 3, 5], mo.ReduceAddOp, None),
        ("...ij->...ji", [[2, 3, 4]], [2, 4, 3], mo.TransposeOp, None),
        ("...i->i", [[2, 3, 4]], [4], mo.ReduceAddOp, None),
        ("ij,ij->", [[2, 3], [1, 3]], [], rmo.MatmulOp, [1, 1, 1]),
        ("i,i->", [[0], [1]], [], mo.ReduceAddOp, None),
        (
            "bsgd,grd->bsgr",
            [[2, "tokens", 4, 16], [4, 8, 16]],
            [2, "tokens", 4, 8],
            rmo.MatmulOp,
            None,
        ),
    ],
)
def test_lowering(
    equation: str,
    shapes: list[list[DimLike]],
    expected: list[DimLike],
    primitive: type[Operation],
    matmul_shape: list[int] | None,
) -> None:
    types = tuple(
        TensorType(DType.float32, shape, DeviceRef.CPU()) for shape in shapes
    )
    staged, _ = _EinsumCaller(equation).stage(types)
    (layout,) = staged.out_layouts
    assert tuple(layout.shape) == tuple(expected)
    assert layout.dtype == DType.float32

    graph = staged.graph
    emitted = [Operation._from_cmlir(op) for op in graph._body.operations]
    matching = [op for op in emitted if isinstance(op, primitive)]
    assert matching
    if matmul_shape is not None:
        (matmul,) = matching
        assert (
            Value.from_mlir(matmul.results[0]).tensor.shape.static_dims
            == matmul_shape
        )
    if equation == "bsgd,grd->bsgr":
        (matmul,) = matching
        lhs, rhs = (Value.from_mlir(v.value).tensor for v in matmul.operands)
        assert lhs.shape[0] == 4 and lhs.shape[2] == 16
        assert lhs.shape[1] == graph.inputs[0].tensor.shape[1] * 2
        assert rhs.shape.static_dims == [4, 16, 8]


def test_invalid_contraction_leaves_graph_usable() -> None:
    types = [
        TensorType(DType.float32, [7, 2, 3], DeviceRef.CPU()),
        TensorType(DType.float32, [3, 2, 5], DeviceRef.CPU()),
        TensorType(DType.float32, [3, 3], DeviceRef.CPU()),
    ]
    with Graph("invalid_einsum", input_types=types) as graph, ensure_context():
        a, b, c = (Tensor.from_graph_value(arg) for arg in graph.inputs)
        before = len(Block._from_cmlir(graph._body))
        with pytest.raises(ValueError, match="label='b'"):
            F.einsum("abc,bcd->ad", a, b)
        with pytest.raises(ValueError, match="diagonal"):
            F.einsum("abb->a", a)
        with pytest.raises(ValueError, match="operand rank"):
            F.einsum("ab->a", a)
        # A valid diagonal must not be staged before a later shape error.
        with pytest.raises(ValueError, match="label='i'"):
            F.einsum("ii,iab->a", c, a)
        assert len(Block._from_cmlir(graph._body)) == before
        graph.output(F.einsum("abc->bca", a))


def test_symbolic_reduction_has_no_runtime_branch() -> None:
    types = [
        TensorType(DType.float32, [2, 3, "contract"], DeviceRef.CPU()),
        TensorType(DType.float32, [2, "contract", 5], DeviceRef.CPU()),
    ]
    staged, _ = _EinsumCaller("bmk,bkn->bmn").stage(tuple(types))
    (layout,) = staged.out_layouts
    assert tuple(layout.shape) == (2, 3, 5)
    names = [op.name for op in staged.graph._body.operations]
    assert "rmo.matmul" in names
    assert "mo.if" not in names


@module_dataclass
class _EinsumCaller(Module[[tuple[Tensor, ...]], Tensor]):
    equation: str

    def forward(self, operands: tuple[Tensor, ...]) -> Tensor:
        return F.einsum(self.equation, *operands)


@pytest.mark.parametrize(
    ("equation", "shapes", "expected"),
    [
        ("", ((),), ()),
        (" , , -> ", ((), (), ()), ()),
        ("zA", ((2, 3),), (3, 2)),
        ("i,i->i", ((3,), (3,)), (3,)),
        ("i,j->ji", ((2,), (3,)), (3, 2)),
        ("iji->j", ((2, 3, 2),), (3,)),
        ("iii->i", ((3, 3, 3),), (3,)),
        ("ii", ((3, 3),), ()),
        ("ii,i->i", ((1, 1), (4,)), (4,)),
        ("i...i->...i", ((2, 3, 2),), (3, 2)),
        ("bbcdc->d", ((1, 1, 3, 2, 3),), (2,)),
        ("i...j,ij...->j...i", ((2, 3, 4), (2, 4, 5, 3)), (4, 5, 3, 2)),
        ("...a->", ((2, 3),), ()),
        ("ab,bc,cd->ad", ((2, 3), (3, 4), (4, 5)), (2, 5)),
        ("ab,bc,bd->acd", ((2, 3), (3, 4), (3, 5)), (2, 4, 5)),
        ("ijp,ipq,ikq->ijk", ((3, 1, 1), (3, 1, 3), (1, 3, 3)), (3, 1, 3)),
        ("i,i->", ((0,), (1,)), ()),
        ("ii->i", ((0, 0),), (0,)),
        ("ijk,k->ij", ((3, 0, 6), (6,)), (3, 0)),
        ("iji->j", (("n", 3, "n"),), (3,)),
        ("ik,kj->ij", ((2, "k"), ("k", 3)), (2, 3)),
        ("bk,k->b", ((2, 1), ("k",)), (2,)),
    ],
)
def test_equation_shapes(
    equation: str,
    shapes: tuple[tuple[DimLike, ...], ...],
    expected: tuple[DimLike, ...],
) -> None:
    types = tuple(
        TensorType(DType.float32, shape, DeviceRef.CPU()) for shape in shapes
    )
    staged, _ = _EinsumCaller(equation).stage(types)
    (layout,) = staged.out_layouts
    assert tuple(layout.shape) == expected
    assert layout.dtype == DType.float32


@pytest.mark.parametrize(
    ("equation", "shapes", "message"),
    [
        ("", (), "operand"),
        ("i,i", ((3,),), "operand"),
        ("i", ((2, 3),), "rank"),
        ("ij...", ((2,),), "rank"),
        ("i . . .", ((2,),), "subscripts"),
        ("i - > i", ((2,),), "subscripts"),
        ("i\t->i", ((2,),), "subscripts"),
        ("i... ...", ((2,),), "ellipsis"),
        ("i->... ...", ((2,),), "ellipsis"),
        ("i->i->i", ((2,),), "subscripts"),
        ("1", ((2,),), "subscripts"),
        ("i->ii", ((2,),), "output label"),
        ("i->j", ((2,),), "output label"),
        ("ii", ((1, 3),), "diagonal"),
        ("ii->i", ((0, 3),), "diagonal"),
        ("...i,...i", ((2, 4), (3, 4)), "label=-1"),
        ("iab,abj->ij", ((2, 3, 4), (4, 3, 2)), "label='a'"),
        ("iji->j", (("n", 3, "m"),), "diagonal"),
        ("ik,kj->ij", ((2, "k_left"), ("k_right", 3)), "label='k'"),
        ("ik,kj->ij", ((2, 3), ("k", 3)), "label='k'"),
    ],
)
def test_equation_errors(
    equation: str, shapes: tuple[tuple[DimLike, ...], ...], message: str
) -> None:
    types = tuple(
        TensorType(DType.float32, shape, DeviceRef.CPU()) for shape in shapes
    )
    with pytest.raises(ValueError, match=message):
        _EinsumCaller(equation).stage(types)
