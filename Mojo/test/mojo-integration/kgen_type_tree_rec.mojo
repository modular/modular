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

# An introduction to `#kgen.type_tree.rec`, using the stdlib `Coord`.
#
#   #kgen.type_tree.rec<Trait, step, node> : R
#
# The attribute treats `node` as the root of a type-level tree of struct types
# and computes a result of type `R` bottom-up.
#
# The child nodes of a struct type are its parameter values that conform to
# `Trait`. If a parameter value is a pack of `Trait`, each element of the pack
# is considered a child node too. Everything else, such as an `Int` parameter,
# is ignored, and a struct type with no children is a leaf.
# For `Coord[*Ts: CoordLike]`, the children are the elements of `Ts`, while
# `ComptimeInt[val: Int]` and `Scalar` are leaves.
#
# `step` describes one node: `step[T: Trait, kids: param_list<R>] -> R`. The
# compiler calls it on every node with the results already computed for that
# node's children, in parameter order. The step never recurses itself, so the
# recursion always terminates.
#
# The attribute stays unevaluated until the whole tree is concrete. Here it is
# used inside generic functions, so it is evaluated during elaboration, once `T`
# is known.

# RUN: %mojo %s | FileCheck %s

from std.builtin.variadics import _MLIR
from std.utils.coord import ComptimeInt, Coord, CoordLike


# Flatten: collect the leaf types of a nested `Coord`, in order. The result type
# `R` is a raw list of `CoordLike` types.
comptime _List = TypeList[Trait=CoordLike, _]._mlir_type


# A leaf becomes a one-element list; any other node joins its children's lists.
comptime _FlattenStep[
    T: CoordLike, kids: _MLIR.KGENParamListType[_List]
]: _List = (
    TypeList.Of[Trait=CoordLike, T].values if ParameterList[kids].length
    == 0 else __mlir_attr[`#kgen.param_list.concat<`, kids, `> :`, _List]
)

# The recursion itself, wrapped in a `TypeList` for convenient access.
comptime Flat[T: CoordLike] = TypeList[
    __mlir_attr[
        `#kgen.type_tree.rec<`,
        CoordLike,
        `, `,
        _FlattenStep[...],
        `, `,
        T,
        `> : `,
        _List,
    ]
]


# Depth: a leaf has depth 1, and any other node is one deeper than its deepest
# child. `R` is `Int` here.
comptime _Max[
    prev: Int, kids: _MLIR.KGENParamListType[Int], i: __mlir_type.index
]: Int = max(prev, ParameterList[kids].__getitem_param__[Int(mlir_value=i)])

comptime _DepthStep[T: CoordLike, kids: _MLIR.KGENParamListType[Int]]: Int = (
    1
    + __mlir_attr[
        `#kgen.param_list.reduce<`,
        Int(0),
        `, `,
        kids,
        `, `,
        _Max[...],
        `> : `,
        +Int,
    ]
)

comptime depth[T: CoordLike] = __mlir_attr[
    `#kgen.type_tree.rec<`,
    CoordLike,
    `, `,
    _DepthStep[...],
    `, `,
    T,
    `> : `,
    +Int,
]


def depth_of[T: CoordLike]() -> Int:
    return depth[T]


def flat_len[T: CoordLike]() -> Int:
    return Flat[T].length


def flat_static[T: CoordLike, i: Int]() -> Int:
    return Flat[T].__getitem_param__[i].static_value


def main():
    # `Scalar` is a runtime leaf; it conforms to `CoordLike` through an
    # extension, which the conformance check handles.
    comptime C = Coord[
        ComptimeInt[2],
        Coord[ComptimeInt[3], Coord[Scalar[DType.int64], ComptimeInt[5]]],
        ComptimeInt[6],
    ]
    # CHECK: 4
    print(depth_of[C]())
    # CHECK-NEXT: 5
    print(flat_len[C]())
    # CHECK-NEXT: 2 3 -1 5 6
    print(
        flat_static[C, 0](),
        flat_static[C, 1](),
        flat_static[C, 2](),
        flat_static[C, 3](),
        flat_static[C, 4](),
    )
