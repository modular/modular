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

# RUN: %parse-mojo-isolated %s --mlir-print-debuginfo -o %t.mlir
# RUN: kgen-opt %t.mlir -lower-semantic-cf -check-lifetimes -verify-parameters -verify-diagnostics | FileCheck %s
# RUN: %parse-mojo-isolated %s --mlir-print-debuginfo --debug-level full -o /dev/null

# Test for CheckLifetimes optimizations.

# The generated closure storage precedes the source declarations. Its witness
# transfers the argument directly; only the capturing implementation destroys it.
# CHECK-LABEL: lit.fn @"add_offset(
# CHECK-SAME: %resource: !Resource owned
# CHECK: [[SLOT:%[^ ]+]] = lit.var.decl "resource" arg
# CHECK: lit.ref.store %resource, [[SLOT]]
# CHECK-NOT: lit.call {{.*}}@Resource::@"__deinit__
# CHECK: [[VALUE:%[0-9]+]] = lit.load.consume [[SLOT]]
# CHECK-NEXT: lit.call {{.*}}@Resource::@"__deinit__{{.*}}([[VALUE]])
# CHECK-NOT: lit.call {{.*}}@Resource::@"__deinit__
# CHECK: hlcf.return
# CHECK-LABEL: lit.fn @"__call__$trait({{.*}}::add_offset::__storage,
# CHECK-SAME: [[ARG:%[^:]+]]: !Resource owned
# CHECK-NOT: lit.call {{.*}}@Resource::@"__deinit__
# CHECK: lit.call {{.*}}::@"add_offset({{.*}}(%{{[0-9]+}}, [[ARG]])
# CHECK-NOT: lit.call {{.*}}@Resource::@"__deinit__
# CHECK: hlcf.return


# CHECK-LABEL: lit.struct.decl @MemExample
struct MemExample(ImplicitlyCopyable):
    var x: Int

    def __init__(out self):
        self.x = 42
        pass

    def noop(self):
        pass

    def __init__(out self, *, deinit move: Self):
        self.x = move.x

    def __init__(out self, *, copy: Self):
        self.x = copy.x

    def __bool__(self) -> Bool:
        return True

    def __deinit__(deinit self):
        pass


# CHECK-LABEL: lit.struct.decl @RegExample
struct RegExample(ImplicitlyCopyable, RegisterPassable):
    def __init__(out self):
        return

    def __init__(out self, *, copy: Self):
        return

    def noop(self):
        pass

    def __deinit__(deinit self):
        pass

    def mutate(mut self):
        pass


# This type is a unique value that cannot be moved without ending lifetime.
# CHECK-LABEL: lit.struct.decl @MemoryUniqueMovable
struct MemoryUniqueMovable(Movable):
    var state: MemExample

    def __init__(out self):
        self.state = MemExample()

    # CHECK: lit.fn @"__init__{{.*}}(*, %move:
    def __init__(out self, *, deinit move: Self):
        # Mercilessly steal 'move's state which could be interesting.

        # CHECK-NEXT: %0 = lit.ref.struct.ger %self[state]
        # CHECK-NEXT: %1 = lit.ref.struct.ger %move[state]
        # CHECK-NEXT: lit.ownership.use %1
        # CHECK-NEXT: lit.call {{.*}}__init__{{.*}}*, "move":
        self.state = move.state^

        # CHECK-NEXT: kgen.param.constant: none
        # CHECK-NEXT: lit.ownership.mark_destroyed %move
        # CHECK-NEXT: hlcf.return


# This type is copyable/moveable.
# CHECK-LABEL: lit.struct.decl @MemoryMovableCopyable
struct MemoryMovableCopyable(ImplicitlyCopyable):
    var state: MemExample

    def __init__(out self):
        self.state = MemExample()

    def __init__(out self, *, deinit move: Self):
        # Mercilessly steal 'move's state which could be interesting.
        self.state = move.state^

    def __init__(out self, *, copy: Self):
        self.state = copy.state

    def __deinit__(deinit self):
        pass


# An overwritten materialized default needs neither materialization nor a dtor.
# CHECK-LABEL: lit.struct.decl @MaterializedDefault
struct MaterializedDefault:
    var field: MemExample

    # CHECK-LABEL: lit.fn @"__init__{{.*}}MaterializedDefault
    # CHECK-NOT: lit.materialize_into
    # CHECK-NOT: @MemExample::@"__deinit__
    # CHECK: lit.call {{.*}}@MemExample::@"__init__
    # CHECK-NOT: lit.materialize_into
    # CHECK-NOT: @MemExample::@"__deinit__
    # CHECK: hlcf.return
    def __init__(out self):
        __mlir_op.`lit.materialize_into`[value=MemExample()](
            __get_mvalue_as_litref(self.field)
        )
        self.field = MemExample()

    # A default used before replacement must still be materialized and destroyed.
    # CHECK-LABEL: lit.fn @"__init__(::Bool)"
    # CHECK: [[FIELD:%.*]] = lit.ref.struct.ger %self[field]
    # CHECK-NEXT: lit.materialize_into [[FIELD]]
    # CHECK: lit.call {{.*}}@MemExample::@"noop
    # CHECK: lit.call {{.*}}@MemExample::@"__deinit__
    # CHECK: lit.call {{.*}}@MemExample::@"__init__
    def __init__(out self, used: Bool):
        __mlir_op.`lit.materialize_into`[value=MemExample()](
            __get_mvalue_as_litref(self.field)
        )
        self.field.noop()
        self.field = MemExample()

    def update(mut self):
        # expected-warning @+1 {{assignment to 'self.field' was never used}}
        __mlir_op.`lit.materialize_into`[value=MemExample()](
            __get_mvalue_as_litref(self.field)
        )
        self.field = MemExample()


struct RegisterMaterializedDefault(TrivialRegisterPassable):
    var field: Int
    var other: Int

    def __init__(out self):
        __mlir_op.`lit.materialize_into`[value=Int(1)](
            __get_mvalue_as_litref(self.field)
        )
        self.field = 2
        self.other = 3


def materialized_out(out result: MaterializedDefault):
    result = MaterializedDefault()
    # expected-warning @+1 {{assignment to 'result.field' was never used}}
    __mlir_op.`lit.materialize_into`[value=MemExample()](
        __get_mvalue_as_litref(result.field)
    )
    result.field = MemExample()


# CHECK-LABEL: lit.fn @"unused_materialized
# CHECK-NOT: lit.materialize_into
# CHECK-NOT: @MemExample::@"__deinit__
# CHECK: hlcf.return
def unused_materialized():
    var _unused: MemExample
    __mlir_op.`lit.materialize_into`[value=MemExample()](
        __get_mvalue_as_litref(_unused)
    )


@fieldwise_init
struct LinearField(Deinitable where False, Movable where False):
    var x: Int


# CHECK-LABEL: lit.struct.decl @LinearMaterializedDefault
struct LinearMaterializedDefault(Deinitable where False, Movable where False):
    var field: LinearField

    # CHECK-LABEL: lit.fn @"__init__{{.*}}LinearMaterializedDefault
    # CHECK-NOT: lit.materialize_into
    # CHECK: lit.call {{.*}}@LinearField::@"__init__
    # CHECK-NOT: lit.materialize_into
    # CHECK: hlcf.return
    def __init__(out self):
        __mlir_op.`lit.materialize_into`[value=LinearField(1)](
            __get_mvalue_as_litref(self.field)
        )
        self.field = LinearField(2)


struct SharedToken(RegisterPassable):
    var id: Int

    def __deinit__(deinit self):
        pass


# MOCO-5754 - Discarding an owned RP value from a non-default addrspace
# doesn't move it out first
# CHECK-LABEL: lit.fn @"discard_shared_token
def discard_shared_token(
    p: Pointer[mut=True, SharedToken, MutUnsafeUntrackedOrigin, address_space=.shared]
):
    # CHECK: [[SRC:%[^ ]+]] = lit.ref.assume_referent_lifetime {{.*}} <take_ownership>
    # CHECK-NEXT: lit.ownership.use [[SRC]]
    # CHECK-NEXT: [[VALUE:%[^ ]+]] = lit.load.consume [[SRC]]
    # CHECK-NEXT: lit.call {{.*}}@SharedToken::@"__deinit__{{.*}}([[VALUE]])
    _ = __unsafe_assume_referent_lifetime[
        __mlir_attr.`#lit.referent_lifetime_mode<take_ownership>`
    ](p._mlir_value)


# CHECK-LABEL: lit.fn @"result_mem1
def result_mem1(var a: MemoryUniqueMovable) -> MemoryUniqueMovable:
    # CHECK-NEXT: lit.ownership.use %a
    # CHECK-NEXT: lit.call {{.*}}__init__{{.*}}move"
    # CHECK-NEXT: kgen.param.constant: none
    # CHECK-NEXT: hlcf.return
    return a^


# CHECK-LABEL: lit.fn @"result_mem3
def result_mem3(var a: MemoryMovableCopyable) -> MemoryMovableCopyable:
    # CHECK-NEXT: lit.ownership.use %a
    # CHECK-NEXT: lit.call {{.*}}__init__{{.*}}move"{{.*}} deinit_mem{{.*}}byref_result
    # CHECK-NEXT: kgen.param.constant: none
    # CHECK-NEXT: hlcf.return
    return a^


# CHECK-LABEL: lit.fn @"self_copy
def self_copy(mut x: MemoryMovableCopyable):
    # Mojo introduces a temporary to avoid exclusivity error.
    # CHECK: %__call_result_tmp__ = lit.var.decl
    # CHECK: lit.call {{.*}}__init__{{.*}}move"
    # CHECK: lit.call {{.*}}__init__{{.*}}move"
    x = x


struct RegUniqueMovable(RegisterPassable):
    def __init__(out self):
        return

    def __deinit__(deinit self):
        pass


struct RegMovableCopyable(ImplicitlyCopyable, RegisterPassable):
    def __init__(out self):
        return

    def __init__(out self, *, copy: Self):
        return

    def __deinit__(deinit self):
        pass


# CHECK-LABEL: lit.fn @"result_reg1
def result_reg1(var a: RegUniqueMovable) -> RegUniqueMovable:
    # CHECK: [[SLOT:%.*]] = lit.var.decl "a" arg
    # CHECK: lit.ownership.use [[SLOT]]
    # CHECK-NEXT: [[AVAL:%.*]] = lit.load.consume [[SLOT]]
    # CHECK: hlcf.return [[AVAL]]
    return a^


# CHECK-LABEL: lit.fn @"result_reg2
def result_reg2(var a: RegMovableCopyable) -> RegMovableCopyable:
    # CHECK: [[SLOT:%.*]] = lit.var.decl "a" arg
    # CHECK: [[A:%.*]] = lit.load.consume [[SLOT]]
    # CHECK: hlcf.return [[A]]
    return a


# CHECK-LABEL: lit.fn @"result_reg3
def result_reg3(var a: RegMovableCopyable) -> RegMovableCopyable:
    # CHECK: [[SLOT:%.*]] = lit.var.decl "a" arg
    # CHECK: lit.ownership.use [[SLOT]]
    # CHECK-NEXT: [[A:%.*]] = lit.load.consume [[SLOT]]
    # CHECK: hlcf.return [[A]]
    return a^


# CHECK-LABEL: lit.fn @"result_reg4
def result_reg4(var a: RegMovableCopyable) -> RegMovableCopyable:
    # CHECK: [[SLOT:%.*]] = lit.var.decl "a" arg
    # CHECK: lit.ownership.use [[SLOT]]
    # CHECK-NEXT: %x = lit.var.decl "x"
    # CHECK-NEXT: [[A:%.*]] = lit.load.consume [[SLOT]]
    # CHECK: lifetime.start %x
    # CHECK-NEXT: lit.ref.store [[A]], %x
    var x = a^

    # CHECK-NEXT: lit.ownership.use %x
    # CHECK-NEXT: [[RES:%.*]] = lit.load.consume %x
    # CHECK-NEXT: lifetime.end %x
    # CHECK-NEXT: hlcf.return [[RES]]
    return x^


# CHECK-LABEL: lit.fn @"takeOwnedInt(
# CHECK-SAME: %x: !Int owned
def takeOwnedInt(var x: Int):
    pass


# CHECK-LABEL: lit.fn @"passFieldToOwnedInt
def passFieldToOwnedInt(var a: MemExample):
    # CHECK-NEXT: %0 = lit.ref.struct.ger %a[x]
    # CHECK-NEXT: %1 = lit.ref.load %0
    # CHECK-NEXT: lit.call {{.*}}__deinit__{{.*}}(%a)
    # CHECK-NEXT: [[RB:%.*]] = kgen.rebind %1
    # CHECK-NEXT: lit.call {{.*}}takeOwnedInt{{.*}}([[RB]])
    takeOwnedInt(a.x)

    # CHECK-NEXT: kgen.param.constant: none


# Generic type: Issue #14018
struct MyGenericType[Type: TrivialRegisterPassable](Movable where False):
    var value: Self.Type

    @implicit
    def __init__(out self, v: Self.Type):
        self.value = v


def takeTwo(var x: RegExample, var y: RegExample):
    pass


def takeTwo(var x: MemExample, var y: MemExample):
    pass


# Check that copies that are immediately destroyed are elided.
# CHECK-LABEL: lit.fn @"optimizeCopyElision
def optimizeCopyElision():
    # CHECK-NEXT: [[TMP:%.*]] = lit.call {{.*}}__init__{{.*}}()
    # CHECK: %a = lit.var.decl "a"
    # CHECK-NEXT: lifetime.start %a
    # CHECK-NEXT: lit.ref.store [[TMP]], %a
    var a = RegExample()

    # We need one copy of 'a' here, not two + dtor.
    # CHECK-NEXT: [[A:%.*]] = lit.ref.immut %a
    # CHECK-NEXT: [[COPY1:%.*]] = lit.call {{.*}}__init__{{.*}}copy"
    # CHECK-NEXT: [[COPY2:%.*]] = lit.load.consume %a
    # CHECK-NEXT: lifetime.end %a

    # CHECK-NEXT: lit.call {{.*}}takeTwo{{.*}}([[COPY1]], [[COPY2]])
    takeTwo(a, a)

    # CHECK-NEXT: %x = lit.var.decl "x"
    # CHECK-NEXT: lifetime.start %x
    # CHECK-NEXT: lit.call {{.*}}__init__{{.*}}(%x)
    var x = MemExample()

    # We need one copy of 'x' here, not two + dtor.

    # CHECK-NEXT: [[IMMREF:%.*]] = lit.ref.immut %x
    # CHECK-NEXT: [[ANON:%.*]] = lit.var.decl "__call_result_tmp__"
    # CHECK-NEXT: lifetime.start [[ANON]]
    # CHECK-NEXT: lit.call {{.*}}__init__{{.*}}copy"
    # CHECK-NEXT: [[IMMREF:%.*]] = lit.ref.immut %x
    # CHECK-NEXT: kgen.param.declare
    # CHECK-NEXT: [[PTR:%.*]] = kgen.rebind %x
    # CHECK-NEXT: lit.call {{.*}}takeTwo{{.*}}([[ANON]], [[PTR]])
    # CHECK-NEXT: lifetime.end %x
    # CHECK-NEXT: lifetime.end [[ANON]]
    takeTwo(x, x)

    # CHECK-NEXT: kgen.param.constant: none


def consume(var value: MemExample):
    pass


# CHECK-LABEL: lit.fn @"copyElisionArgument
def copyElisionArgument(var value: MemExample):
    # CHECK-NEXT: %0 = lit.ref.immut %value
    # CHECK-NEXT: kgen.param.declare
    # CHECK-NEXT: %1 = kgen.rebind %value
    # CHECK-NEXT: call {{.*}}consume{{.*}}(%1)
    # CHECK-NEXT: %none =
    consume(value)


# CHECK-LABEL: lit.fn @"optimizeCopyToMove
def optimizeCopyToMove():
    # All the copy ctors should be eliminated in favor of moves.

    # CHECK: %m1 = lit.var.decl
    # CHECK-NEXT: lifetime.start %m1
    # CHECK-NEXT: lit.call {{.*}}__init__{{.*}}(%m1)
    var m1 = MemExample()
    # CHECK-NEXT: [[IMMREF:%.*]] = lit.ref.immut %m1
    # CHECK-NEXT: lit.call {{.*}}noop{{.*}}([[IMMREF]])
    m1.noop()

    # CHECK-NEXT: kgen.param.declare *"m2`
    # CHECK-NEXT: [[IMMREF:%.*]] = lit.ref.immut %m1
    # CHECK-NEXT: [[M2:%.*]] = kgen.rebind %m1
    var m2 = m1
    # CHECK-NEXT: [[IMMREF:%.*]] = lit.ref.immut [[M2]]
    # CHECK-NEXT: lit.call {{.*}}noop{{.*}}([[IMMREF]])
    m2.noop()

    # CHECK-NEXT: kgen.param.declare *"m3`
    # CHECK-NEXT: [[IMMREF:%.*]] = lit.ref.immut [[M2]]
    # CHECK-NEXT: [[M3:%.*]] = kgen.rebind [[M2]]
    var m3 = m2

    # CHECK-NEXT: [[IMMREF:%.*]] = lit.ref.immut [[M3]]
    # CHECK-NEXT: lit.call {{.*}}noop{{.*}}([[IMMREF]])
    m3.noop()
    # CHECK-NEXT: lit.call {{.*}}__deinit__{{.*}}([[M3]])
    # CHECK-NEXT: lit.var.lifetime.end %m1

    # All the copyinit's should be removed.

    # CHECK-NEXT: [[TMP:%.*]] = lit.call {{.*}}__init__{{.*}}()
    # CHECK-NEXT: %r1 = lit.var.decl "r1"
    # CHECK-NEXT: lifetime.start %r1
    # CHECK-NEXT: lit.ref.store [[TMP]], %r1
    var r1 = RegExample()
    # CHECK-NEXT: [[R1:%.*]] = lit.ref.immut %r1
    # CHECK-NEXT: lit.call {{.*}}noop{{.*}}([[R1]])
    r1.noop()

    # CHECK-NEXT: %r2 = lit.var.decl "r2"
    # CHECK-NEXT: [[TMP:%.*]] = lit.load.consume %r1
    # CHECK-NEXT: lit.var.lifetime.end %r1
    # CHECK-NEXT: lit.var.lifetime.start %r2
    # CHECK-NEXT: lit.ref.store [[TMP]], %r2
    var r2 = r1
    # CHECK-NEXT: [[R2I:%.*]] = lit.ref.immut %r2
    # CHECK-NEXT: lit.call {{.*}}noop{{.*}}([[R2I]])
    r2.noop()

    # CHECK-NEXT: %r3 = lit.var.decl "r3"
    # CHECK-NEXT: [[TMP:%.*]] = lit.load.consume %r2
    # CHECK-NEXT: lit.var.lifetime.end %r2
    # CHECK-NEXT: lit.var.lifetime.start %r3
    # CHECK-NEXT: lit.ref.store [[TMP]], %r3
    var r3 = r2
    # CHECK-NEXT: [[R3I:%.*]] = lit.ref.immut %r3
    # CHECK-NEXT: lit.call {{.*}}noop{{.*}}([[R3I]])
    r3.noop()
    # CHECK-NEXT: [[ARG:%.*]] = lit.load.consume %r3
    # CHECK-NEXT: lit.call {{.*}}__deinit__{{.*}}([[ARG]])
    # CHECK-NEXT: lifetime.end %r3


# This is an integration test for elideCopyDestroyPair
# CHECK-LABEL: lit.fn @"optimize_copies
def optimize_copies() -> MemExample:
    # CHECK: lit.call {{.*}}__init__{{.*}}(%x
    var x = MemExample()

    # Optimized away, so the vardecl is gone, but the lifetime still gets
    # declared.
    # CHECK-NOT: lit.var.decl
    # CHECK: kgen.param.declare *"y`2":
    var y = x
    # CHECK-NOT: lit.var.decl
    # CHECK: kgen.param.declare *"z`3":
    # CHECK-NOT: lit.var.decl
    var z = y
    # CHECK: lit.call {{.*}}__init__{{.*}}move"
    return z


# This is not optimized, because there are no destructors for CheckLifetimes
# to insert, so it is a different optimization.


# CHECK-LABEL: lit.fn @"optimize_transfers
# Issue #34138
def optimize_transfers() -> MemExample:
    # CHECK: lit.call {{.*}}__init__{{.*}}(%x
    var x = MemExample()

    # CHECK: lit.call {{.*}}__init__{{.*}}move"
    var y = x^
    # CHECK: lit.call {{.*}}__init__{{.*}}move"
    var z = y^
    # CHECK: lit.call {{.*}}__init__{{.*}}move"
    return z^


struct Resource(RegisterPassable):
    var value: Int

    def __init__(out self, value: Int):
        self.value = value

    def __deinit__(deinit self):
        pass

    # CHECK-LABEL: lit.fn @"release_resource(
    # CHECK-SAME: %self: !Resource deinit_in_reg
    # CHECK: [[SELF:%.*]] = lit.var.decl "self" arg
    # CHECK-NOT: lit.call {{.*}}__deinit__
    # CHECK: lit.ownership.mark_destroyed [[SELF]]
    # CHECK: hlcf.return
    def release_resource(deinit self):
        self.value = 42

    # CHECK-LABEL: lit.fn @"release_resource_on_error(
    # CHECK-SAME: %self: !Resource deinit_in_reg
    # CHECK: [[SELF:%.*]] = lit.var.decl "self" arg
    # CHECK-NOT: lit.call {{.*}}__deinit__
    # CHECK: lit.ownership.mark_destroyed [[SELF]]
    # CHECK: lit.error_return
    def release_resource_on_error(deinit self) raises:
        self.value = 42
        raise Error()


# CHECK-LABEL: lit.fn @"take(
# CHECK-SAME: %resource: !Resource owned
# CHECK: lit.call {{.*}}__deinit__
# CHECK-NOT: lit.call {{.*}}__deinit__
# CHECK: hlcf.return
def take(var resource: Resource) -> Int:
    resource.value = 42
    return resource.value


# CHECK-LABEL: lit.fn @"pass_temporary()
# CHECK: [[VALUE:%[0-9]+]] = lit.call {{.*}}__init__
# CHECK-NEXT: {{.*}}lit.call {{.*}}take{{.*}}([[VALUE]])
def pass_temporary() -> Int:
    return take(Resource(0))


# CHECK-LABEL: lit.fn @"pass_local()
# CHECK-NOT: lit.call {{.*}}__deinit__
# CHECK: [[VALUE:%[0-9]+]] = lit.load.consume %resource
# CHECK: lit.call {{.*}}take{{.*}}([[VALUE]])
# CHECK-NOT: lit.call {{.*}}__deinit__
def pass_local() -> Int:
    var resource = Resource(0)
    return take(resource^)


# CHECK-LABEL: lit.fn @"pass_indirect(
# CHECK: [[VALUE:%[0-9]+]] = lit.call {{.*}}__init__
# CHECK-NEXT: {{.*}}lit.call_indirect tail %callee([[VALUE]])
def pass_indirect(callee: def(var Resource) thin -> Int) -> Int:
    return callee(Resource(0))


# CHECK-LABEL: lit.fn @"release_temporary()
# CHECK: [[VALUE:%[0-9]+]] = lit.call {{.*}}__init__
# CHECK-NEXT: {{.*}}lit.call {{.*}}release_resource{{.*}}([[VALUE]])
def release_temporary():
    Resource(0).release_resource()


# CHECK-LABEL: lit.fn @"drop_temporary()
# CHECK: [[VALUE:%.*]] = lit.call {{.*}}Resource::@"__init__
# CHECK-NEXT: lit.ownership.use [[VALUE]]
# CHECK-NEXT: lit.call {{.*}}Resource::@"__deinit__{{.*}}([[VALUE]]) {{.*}}deinit_in_reg
def drop_temporary():
    _ = Resource(0)


def resource_ref(ref value: Resource) -> ref[value] Resource:
    return value


# CHECK-LABEL: lit.fn @"overwrite_resource(
# CHECK: [[DEST:%[0-9]+]] = lit.call {{.*}}@"resource_ref
# CHECK: [[NEW:%[0-9]+]] = lit.call {{.*}}@Resource::@"__init__
# CHECK-NEXT: [[OLD:%[0-9]+]] = lit.load.consume [[DEST]]
# CHECK-NEXT: lit.call {{.*}}@Resource::@"__deinit__{{.*}}([[OLD]])
# CHECK-NEXT: lit.ref.store [[NEW]], [[DEST]]
# CHECK-NOT: lit.call {{.*}}@Resource::@"__deinit__
# CHECK: hlcf.return
def overwrite_resource(mut value: Resource, new_value: Int):
    resource_ref(value) = Resource(new_value)


def borrow_resource(resource: Resource) -> Int:
    return resource.value


# CHECK-LABEL: lit.fn @"pass_to_borrowing_thunk()
# CHECK: lit.alias.decl {{.*}}def(var {{.*}}@"borrow_resource(
# CHECK: [[ARG:%[0-9]+]] = lit.call {{.*}}@Resource::@"__init__
# CHECK-NEXT: lit.call tail[{{.*}}!Resource owned{{.*}}: #alias_callee{{[0-9]*}}]([[ARG]])
def pass_to_borrowing_thunk() -> Int:
    comptime callee: def(var Resource) thin -> Int = borrow_resource
    return callee(Resource(0))


def call_owned_closure(callee: Some[def(var Resource) -> Int]) -> Int:
    return callee(Resource(0))


def pass_to_owned_closure(offset: Int) -> Int:
    def add_offset(var resource: Resource) {offset} -> Int:
        return resource.value + offset

    return call_owned_closure(add_offset)


struct OwnedContext(RegisterPassable):
    var resource: Resource

    def __init__(out self):
        self.resource = Resource(0)

    # CHECK-LABEL: lit.fn @"__enter__({{.*}}::OwnedContext$)"
    # CHECK-SAME: %self: !OwnedContext owned
    # CHECK: lit.call {{.*}}@OwnedContext::@"__deinit__
    # CHECK-NOT: lit.call {{.*}}@OwnedContext::@"__deinit__
    # CHECK: hlcf.return
    def __enter__(var self) -> Int:
        return self.resource.value


# CHECK-LABEL: lit.fn @"enter_owned_context()
# CHECK-NOT: lit.call {{.*}}@OwnedContext::@"__deinit__
# CHECK: [[ARG:%[0-9]+]] = lit.load.consume %context
# CHECK: lit.ref.store [[ARG]], %$CONTEXTMGR
# CHECK-NEXT: [[SELF:%[0-9]+]] = lit.load.consume %$CONTEXTMGR
# CHECK-NEXT: lit.var.lifetime.end %$CONTEXTMGR
# CHECK-NEXT: lit.call {{.*}}@OwnedContext::@"__enter__{{.*}}([[SELF]])
# CHECK-NOT: lit.call {{.*}}@OwnedContext::@"__deinit__
# CHECK: {{^    }[[:space:]]*$}}
def enter_owned_context() -> Int:
    var context = OwnedContext()
    with context^ as value:
        return value


struct NonCopyableValue(RegisterPassable):
    var value: Int

    @implicit
    def __init__(out self, value: Int):
        self.value = value


# CHECK-LABEL: lit.fn @"borrow_noncopyable_value(
# CHECK-SAME: %value: !NonCopyableValue)
# CHECK: lit.struct.extract %value[value]
def borrow_noncopyable_value(value: NonCopyableValue) -> Int:
    return value.value


# CHECK-LABEL: lit.fn @"pass_noncopyable_value(
# CHECK: [[VALUE:%[0-9]+]] = lit.ref.load %value
# CHECK: lit.call {{.*}}@"borrow_noncopyable_value{{.*}}([[VALUE]])
def pass_noncopyable_value() -> Int:
    var value = NonCopyableValue(42)
    return borrow_noncopyable_value(value)


struct OwnsRegisterBorrow(RegisterPassable):
    var value: NonCopyableValue

    def __init__(out self):
        self.value = NonCopyableValue(42)

    def __deinit__(deinit self):
        pass


# CHECK-LABEL: lit.fn @"borrow_noncopyable_field(
# CHECK: [[FIELD:%[0-9]+]] = lit.ref.struct.ger %owner[value]
# CHECK: lit.call {{.*}}@"borrow_noncopyable_value
# CHECK-NEXT: lit.ownership.use [[FIELD]]
# CHECK: lit.call {{.*}}@OwnsRegisterBorrow::@"__deinit__
def borrow_noncopyable_field() -> Int:
    var owner = OwnsRegisterBorrow()
    return borrow_noncopyable_value(owner.value)


struct TrivialCopyValue(ImplicitlyCopyable, RegisterPassable):
    var value: Int

    @implicit
    def __init__(out self, value: Int):
        self.value = value


struct NontrivialCopyValue(ImplicitlyCopyable, RegisterPassable):
    var value: Int

    @implicit
    def __init__(out self, value: Int):
        self.value = value

    def __init__(out self, *, copy: Self):
        self.value = copy.value + 1


def choose_borrow(value: TrivialCopyValue):
    pass


def choose_borrow(value: NontrivialCopyValue):
    pass


def choose_borrow(value: NonCopyableValue):
    pass


# CHECK-LABEL: lit.fn @"rank_register_borrows(
# CHECK: lit.call {{.*}}@"choose_borrow(ownership_opzns::TrivialCopyValue)"
def rank_register_borrows(value: Int):
    choose_borrow(value)


def borrow_generic[T: AnyType](value: T):
    pass


# CHECK-LABEL: lit.fn @"forward_noncopyable_value(
# CHECK-SAME: %value: !NonCopyableValue)
# CHECK: [[SPILL:%[^ ]+]] = lit.var.decl
# CHECK: lit.ref.store %value, [[SPILL]]
# CHECK: [[BORROW:%[0-9]+]] = lit.ref.immut [[SPILL]]
# CHECK-NEXT: lit.call {{.*}}@"borrow_generic{{.*}}([[BORROW]])
def forward_noncopyable_value(value: NonCopyableValue):
    borrow_generic(value)


# CHECK-LABEL: lit.fn @"capture_noncopyable_value(
# CHECK: lit.ref.store %value, [[CAPTURE_SPILL:%[^ ]+]]
# CHECK: lit.ref.immut [[CAPTURE_SPILL]]
def capture_noncopyable_value(value: NonCopyableValue) -> Int:
    def get_value() {imm value} -> Int:
        return value.value

    return get_value()


# The thunk owns the register value but the target only borrows its spill.
# CHECK-LABEL: lit.fn @"def(var {{[^|]*}}::Resource) thin -> {{[^|]*}}|def(resource: {{[^)]*}}::Resource)
# CHECK-SAME: ([[OWNED:%[0-9]+]][*""]: !Resource owned)
# CHECK-NEXT: [[SPILL:%[^ ]+]] = lit.var.decl
# CHECK-NEXT: lit.var.lifetime.start [[SPILL]]
# CHECK-NEXT: lit.ref.store [[OWNED]], [[SPILL]]
# CHECK-NEXT: [[BORROW:%[0-9]+]] = lit.ref.immut [[SPILL]]
# CHECK-NEXT: [[RESULT:%[0-9]+]] = lit.call{{.*}} imm_mem) -> !Int>: callee]{{.*}}([[BORROW]])
# CHECK-NEXT: [[VALUE:%[0-9]+]] = lit.load.consume [[SPILL]]
# CHECK-NEXT: lit.call {{.*}}@Resource::@"__deinit__{{.*}}([[VALUE]])
# CHECK-NEXT: lit.var.lifetime.end [[SPILL]]
# CHECK-NEXT: hlcf.return [[RESULT]]
