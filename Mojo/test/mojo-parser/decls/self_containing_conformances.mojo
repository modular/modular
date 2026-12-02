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

# RUN: %parse-mojo-isolated -verify-diagnostics %s

# A field or payload type can contain the type that declares it, as
# `List[Self]` or `ArcPointer[Self]` does. Its conformance then depends on that
# type's own conformance. Related to MOCO-5203.


# Conforms as `ArcPointer` does: only when its element type does.
struct Box[T: AnyType](
    Copyable where conforms_to(T, Copyable),
    Deinitable where conforms_to(T, Deinitable),
    ImplicitlyCopyable where conforms_to(T, ImplicitlyCopyable),
    Movable,
):
    var x: Int

    def __init__(out self):
        self.x = 0

    def __deinit__(deinit self) where conforms_to(Self.T, Deinitable):
        pass


struct Node(Movable):
    var kid: Box[Node]


struct GenericNode[T: Deinitable & Movable](Movable):
    var value: Self.T
    var kid: Box[GenericNode[Self.T]]


__union Tree(Movable):
    case leaf(Int)
    case node(Box[Tree], Box[Tree])


__union Expr(ImplicitlyCopyable):
    case const(Float64)
    case neg(Box[Expr])


# Mutually recursive types: each one's conformance depends on the other's.
struct Even(Movable):
    var next: Box[Odd]


struct Odd(Movable):
    var next: Box[Even]


__union Ping(ImplicitlyCopyable):
    case stop(Int)
    case pong(Box[Pong])


__union Pong(ImplicitlyCopyable):
    case stop(Int)
    case ping(Box[Ping])


__union Branch(Movable):
    case root(Int)
    case leaf(Box[Leaf])


struct Leaf(Movable):
    var parent: Box[Branch]


# The other fields and payloads are still checked.
struct Resource(Movable, not Deinitable):
    var x: Int


struct NodeWithResource(Movable):
    var kid: Box[NodeWithResource]
    # expected-error @+1 {{field 'res' has non-'Deinitable' type 'Resource'}}
    var res: Resource


struct EvenWithResource(Movable):
    var next: Box[OddWithResource]
    # expected-error @+1 {{field 'res' has non-'Deinitable' type 'Resource'}}
    var res: Resource


struct OddWithResource(Movable):
    var next: Box[EvenWithResource]


__union BranchWithResource(Movable):
    case root(Int)
    case leaf(Box[LeafWithResource])


struct LeafWithResource(Movable):
    var parent: Box[BranchWithResource]
    # expected-error @+1 {{field 'res' has non-'Deinitable' type 'Resource'}}
    var res: Resource


__union TreeWithResource(Movable):
    case node(Box[TreeWithResource])
    # expected-error @+1 {{case 'res' has non-'Deinitable' payload type 'Resource'}}
    case res(Resource)


struct Shared(Copyable, Movable):
    var x: Int


__union ExprWithShared(ImplicitlyCopyable):
    case neg(Box[ExprWithShared])
    # expected-error @+1 {{case 'shared' has non-'ImplicitlyCopyable' payload type 'Shared'}}
    case shared(Shared)
