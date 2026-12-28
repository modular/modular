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

# RUN: %parse-mojo-isolated %s | FileCheck %s

from std.builtin.stubs import _MLIR


trait Tree:
    pass


struct Leaf[v: Int](Tree):
    pass


struct Node[*Ts: Tree](Tree):
    pass


# `n` is not a type, and `T` does not conform to `Tree`: neither is a child.
struct Mixed[a: Tree, n: Int, T: AnyType, b: Tree](Tree):
    pass


struct NotTree:
    pass


trait Other:
    pass


struct Both[v: Int](Other, Tree):
    pass


struct DTypeLeaf[dtype: __mlir_type.`!kgen.dtype`](Tree):
    pass


# The child's declared trait is wider than the trait the step accepts.
struct Wide[c: Tree & Other](Tree):
    pass


comptime _Max[
    prev: Int, kids: _MLIR.KGENParamListType[Int], i: __mlir_type.index
]: Int = (
    prev if prev
    > ParameterList[kids].__getitem_param__[Int(mlir_value=i)] else ParameterList[
        kids
    ].__getitem_param__[Int(mlir_value=i)]
)

comptime _Sum[
    prev: Int, kids: _MLIR.KGENParamListType[Int], i: __mlir_type.index
]: Int = prev + ParameterList[kids].__getitem_param__[Int(mlir_value=i)]

comptime _DepthStep[T: Tree, kids: _MLIR.KGENParamListType[Int]]: Int = (
    1
    + __mlir_attr[
        `#kgen.param_list.reduce<`, Int(0), `, `, kids, `, `, _Max[...], `> : `, +Int
    ]
)

comptime depth[T: Tree] = __mlir_attr[
    `#kgen.type_tree.rec<`, Tree, `, `, _DepthStep[...], `, `, T, `> : `, +Int
]

comptime _LeafCountStep[T: Tree, kids: _MLIR.KGENParamListType[Int]]: Int = (
    1 if ParameterList[kids].length
    == 0 else __mlir_attr[
        `#kgen.param_list.reduce<`, Int(0), `, `, kids, `, `, _Sum[...], `> : `, +Int
    ]
)

comptime leaf_count[T: Tree] = __mlir_attr[
    `#kgen.type_tree.rec<`, Tree, `, `, _LeafCountStep[...], `, `, T, `> : `, +Int
]


# CHECK-LABEL: lit.fn @"test_depth()"
# CHECK-NEXT: kgen.param.constant: {{.*}} = <rebind(:!Int {:scalar<index> 4})>
def test_depth() -> Int:
    return depth[Node[Leaf[0], Node[Node[Leaf[1]], Leaf[2]], Leaf[3]]]


# CHECK-LABEL: lit.fn @"test_leaf()"
# CHECK-NEXT: kgen.param.constant: {{.*}} = <rebind(:!Int {:scalar<index> 1})>
def test_leaf() -> Int:
    return depth[Leaf[0]]


# CHECK-LABEL: lit.fn @"test_mixed()"
# CHECK-NEXT: kgen.param.constant: {{.*}} = <rebind(:!Int {:scalar<index> 3})>
def test_mixed() -> Int:
    return leaf_count[Mixed[Leaf[0], 7, NotTree, Node[Leaf[1], Leaf[2]]]]


# CHECK-LABEL: lit.fn @"test_wide()"
# CHECK-NEXT: kgen.param.constant: {{.*}} = <rebind(:!Int {:scalar<index> 2})>
def test_wide() -> Int:
    return depth[Wide[Both[0]]]


# CHECK-LABEL: lit.fn @"test_generic[
# CHECK: #kgen.type_tree.rec<
def test_generic[T: Tree]() -> Int:
    return depth[Node[Leaf[0], T]]


# A symbolic `Int` can never be a child, so the tree is already concrete.
# CHECK-LABEL: lit.fn @"test_symbolic_int[
# CHECK-NEXT: kgen.param.constant: {{.*}} = <rebind(:!Int {:scalar<index> 3})>
def test_symbolic_int[n: Int]() -> Int:
    return depth[Node[Leaf[n], Node[Leaf[n]]]]


# CHECK-LABEL: lit.fn @"test_symbolic_mixed[
# CHECK-NEXT: kgen.param.constant: {{.*}} = <rebind(:!Int {:scalar<index> 2})>
def test_symbolic_mixed[n: Int]() -> Int:
    return leaf_count[Mixed[Leaf[0], n, NotTree, Leaf[n]]]


# A symbolic `!kgen.dtype` can never be a child either.
# CHECK-LABEL: lit.fn @"test_symbolic_dtype[
# CHECK-NEXT: kgen.param.constant: {{.*}} = <rebind(:!Int {:scalar<index> 2})>
def test_symbolic_dtype[dtype: __mlir_type.`!kgen.dtype`]() -> Int:
    return depth[Node[DTypeLeaf[dtype], Leaf[0]]]
