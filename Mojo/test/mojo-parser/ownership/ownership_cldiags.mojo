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

# RUN: %parse-mojo-isolated %s -mlir-print-debuginfo | kgen-opt -lower-semantic-cf -check-lifetimes -verify-parameters -verify-diagnostics

def use(x: Some[AnyType]):
    pass


def consume_trivially_deinitable[T: Deinitable](var value: T):
    _ = value


def test_trivial_destroy_still_tracks_moves[T: Deinitable & Movable](
    var value: T,  # expected-note {{'value' declared here}}
) where T.__unsafe_is_trivially_deinitable:
    consume_trivially_deinitable(value^)
    use(value)  # expected-error {{use of uninitialized value 'value'}}


# MOCO-5725: Assigning through a pointer outside the default address space
# destroys the old value there. The arms of an enclosing `comptime if` prove
# that the destructor is trivial the same way a `where` clause does.
comptime _Trivial[T: ImplicitlyCopyable & Deinitable] = (
    T.__unsafe_is_trivially_copyable and T.__unsafe_is_trivially_deinitable
)


def store_where[T: ImplicitlyCopyable & Deinitable, o: MutOrigin](
    p: Pointer[T, o, address_space=.shared], value: T
) where _Trivial[T]:
    p[] = value


def store_if[T: ImplicitlyCopyable & Deinitable, o: MutOrigin](
    p: Pointer[T, o, address_space=.shared], value: T
):
    comptime if _Trivial[T]:
        p[] = value


# The else arm assumes the negation of every earlier condition.
def store_else[T: ImplicitlyCopyable & Deinitable, o: MutOrigin](
    p: Pointer[T, o, address_space=.shared], value: T
):
    comptime if not T.__unsafe_is_trivially_deinitable:
        pass
    elif not T.__unsafe_is_trivially_copyable:
        pass
    else:
        p[] = value


# The continuation of a `comptime guard` is its successful arm.
def store_guard[T: ImplicitlyCopyable & Deinitable, o: MutOrigin](
    p: Pointer[T, o, address_space=.shared], value: T
):
    comptime guard _Trivial[T] else:
        return
    p[] = value


def store_elif[T: ImplicitlyCopyable & Deinitable, o: MutOrigin](
    p: Pointer[T, o, address_space=.shared], value: T
):
    comptime if T.__unsafe_is_trivially_movable:
        pass
    elif _Trivial[T]:
        p[] = value


def store_nested[T: ImplicitlyCopyable & Deinitable, o: MutOrigin](
    p: Pointer[T, o, address_space=.shared], value: T
):
    comptime if T.__unsafe_is_trivially_deinitable:
        comptime if T.__unsafe_is_trivially_copyable:
            p[] = value


def store_copy_only[T: ImplicitlyCopyable & Deinitable, o: MutOrigin](
    p: Pointer[T, o, address_space=.shared], value: T
):
    comptime if T.__unsafe_is_trivially_copyable:
        # expected-error @+1 {{cannot destroy value in non-default address space}}
        p[] = value


# The condition of an earlier `comptime if` does not hold after it.
def store_after_if[T: ImplicitlyCopyable & Deinitable, o: MutOrigin](
    p: Pointer[T, o, address_space=.shared], value: T
):
    comptime if _Trivial[T]:
        pass
    comptime if T.__unsafe_is_trivially_copyable:
        # expected-error @+1 {{cannot destroy value in non-default address space}}
        p[] = value


# MOCO-5725: A `conforms_to(T, Deinitable)` arm refines `T`, so values of type
# `T` can be destroyed inside it. The arm does not mention `value`, so the
# parser does not rebind it to the refined type.
def destroy_if_deinitable[T: Movable](var value: T):
    comptime if conforms_to(T, Deinitable):
        pass
    else:
        abort()


# The refinement does not apply to a destructor that runs after the arm.
def destroy_after_deinitable_if[T: Movable](var value: T):
    comptime if conforms_to(T, Deinitable):
        use(value)
    # expected-error @+2 {{abandoned without being explicitly destroyed}}
    # expected-note @+1 {{consider adding trait conformance to Deinitable}}
    use(value)


struct CondDeinitable[T: Movable](
    Deinitable where conforms_to(T, Deinitable), Movable
):
    var value: Self.T


# The arm proves the condition of the conditional `Deinitable` conformance.
def destroy_cond_deinitable[T: Movable](var value: CondDeinitable[T]):
    comptime if conforms_to(T, Deinitable):
        use(value)
    else:
        abort()


def destroy_after_cond_deinitable_if[T: Movable](
    var value: CondDeinitable[T],
):
    comptime if conforms_to(T, Deinitable):
        use(value)
    # expected-error @+1 {{abandoned without being explicitly destroyed}}
    use(value)


struct Empty(ImplicitlyCopyable):
    def __init__(out self):
        pass


struct MemExample(ImplicitlyCopyable):
    var x: Int
    var y: Int

    # expected-error @+1 {{'self.x' is uninitialized at the implicit return from this function}}
    def __init__(out self):  # expected-note {{'self' declared here}}
        pass

    # expected-error @+1 {{'self.y' is uninitialized at the implicit return from this function}}
    def __init__(
        out self, *, copy: Self  # expected-note {{'self' declared here}}
    ):
        self.x = copy.x

    def noop(self):
        pass

    def consume(var self):
        pass

    def __deinit__(deinit self):
        pass


struct RegExample(ImplicitlyCopyable, RegisterPassable):
    var regstate: Int

    def __init__(out self):
        self.regstate = 1

    def __init__(out self, *, copy: Self):
        self.regstate = 12

    def __deinit__(deinit self):
        pass

    def consume(var self):
        pass


def use(x: RegExample):
    pass


##===----------------------------------------------------------------------===##
# Simple cases.
##===----------------------------------------------------------------------===##


def use_of_empty() -> Empty:
    var a: Empty  # expected-note {{'a' declared here}}
    return a  # expected-error {{use of uninitialized value 'a'}}


def use_of_init() -> RegExample:
    var a = RegExample()
    return a  # OK!


def use_of_init2() -> MemExample:
    var a = MemExample()
    return a  # OK!


def use_of_uninit() -> RegExample:
    var a: RegExample  # expected-note {{'a' declared here}}
    return a  # expected-error {{use of uninitialized value 'a'}}


def use_of_uninit2() -> MemExample:
    var a: MemExample  # expected-note {{'a' declared here}}
    return a  # expected-error {{use of uninitialized value 'a'}}


def invalid_partial_init() -> MemExample:
    var a: MemExample  # expected-note {{'a' declared here}}
    a.x = 42
    a.y = 42
    return a  # expected-error {{'a' used with all fields manually initialized but without calling an '__init__' method}}


def field_sensitive():
    var a: MemExample  # expected-note {{'a' declared here}}
    a.x = 1
    use(a)  # expected-error {{use of uninitialized value 'a.y'}}

    var b = MemExample()
    b.x = 1
    b.y = 2
    use(b)  # Ok


# Issue #12859, bad location info
def take_int(a: Int):
    pass


def uninit_lvalue_int():
    var x: Int  # expected-note {{'x' declared here}}
    take_int(x)  # expected-error {{use of uninitialized value 'x'}}


# Return-specific errors.
def return_error1(mut a: MemExample):  # expected-note {{'a' declared here}}
    a^.consume()
    return  # expected-error {{'a' is uninitialized at return from this function}}


# expected-error @+1 {{'a' is uninitialized at the implicit return from this function}}
def return_error2(mut a: RegExample):  # expected-note {{'a' declared here}}
    a^.consume()


##===----------------------------------------------------------------------===##
# Control flow
##===----------------------------------------------------------------------===##


def use_of_uninit_if(cond: Bool):
    var a: MemExample
    if cond:
        a = MemExample()
    else:
        a = MemExample()
    use(a)  # Ok

    var b: MemExample  # expected-note {{'b' declared here}}
    if cond:
        b = MemExample()
    use(b)  # expected-error {{use of uninitialized value 'b'}}

    var c: MemExample
    if True:
        c = MemExample()
    use(c)  # Ok due to the "if True:".


def use_of_uninit_while(cond: Bool):
    var a: MemExample
    if cond:
        # Infinite loop never returns
        while True:
            pass
    else:
        a = MemExample()
    use(a)  # Ok

    var b: RegExample  # expected-note {{'b' declared here}}
    while cond:
        b = RegExample()

    use(b)  # expected-error {{use of uninitialized value 'b'}}


def use_of_uninit_raise(cond: Bool):
    var a: MemExample
    try:
        raise Error()
    except:
        a = MemExample()
        pass
    use(a)  # ok

    var b: MemExample
    try:
        b = MemExample()
        raise Error()
    except:
        pass
    use(b)  # ok

    var c: MemExample  # expected-note {{'c' declared here}}
    try:
        if cond:
            c = MemExample()
            raise Error()
        else:
            raise Error()
    except:
        pass
    use(c)  # expected-error {{use of uninitialized value 'c'}}

    var d: MemExample
    try:
        if cond:
            raise Error()
    except:
        d = MemExample()
    else:
        d = MemExample()
    use(d)  # Ok


def may_raise() raises -> MemExample:
    return MemExample()


def reassign_might_raise():
    var value = MemExample()
    try:
        # 'value' is passed directly as the MLValue slot to the raising call,
        # meaning the current value has to be destroyed before the call.
        value = may_raise()
        _ = value
    except:
        # If the call raises, then the value is known to be uninitialized.
        _ = value


# expected-note @below {{'out' declared here}}
def uninitialized_result(c: Bool, out out: MemExample):
    if c:
        # expected-error @below {{'out' is uninitialized at return from this function}}
        return
    out = MemExample()


def test_unreachable_after_abort():
    abort()
    # expected-warning @+1 {{unreachable code after function that never returns}}
    var x = 4 + 5


@no_inline
def throwonly() raises -> Never:
    abort()


def test_unreachable_after_throwonly() raises:
    throwonly()
    # expected-warning @+1 {{unreachable code after function that never returns}}
    var x = 4 + 5


def test_unreachable_after_comptime_assert_false():
    comptime assert False
    # expected-warning @+1 {{unreachable code after compile-time assertion failure}}
    return


##===----------------------------------------------------------------------===##
# Complex aggregates
##===----------------------------------------------------------------------===##


struct TwoRegs(ImplicitlyCopyable):
    var reg1: RegExample
    var reg2: RegExample

    def __init__(out self):
        self.reg1 = RegExample()
        self.reg2 = RegExample()


struct TwoRegsRP(Copyable, RegisterPassable):
    var reg1: RegExample
    var reg2: RegExample

    def __init__(out self):
        self.reg1 = RegExample()
        self.reg2 = RegExample()


struct MoreComplexExample(ImplicitlyCopyable):
    var mem: MemExample
    var reg: TwoRegs

    def __init__(out self):
        var result: MoreComplexExample  # expected-note {{'result' declared here}}
        result.mem = MemExample()
        result.reg.reg2 = RegExample()
        self = result  # expected-error {{use of uninitialized value 'result.reg.reg1'}}

    def __deinit__(deinit self):
        pass


def use(x: MoreComplexExample):
    pass


def testClosure(a: Bool):
    if a:
        return

    @always_inline
    def thing() {imm} -> MemExample:
        var x: MemExample  # expected-note {{'x' declared here}}
        return x  # expected-error {{use of uninitialized value 'x'}}

    _ = thing()


# expected-error @+1 {{field 'x.mem' destroyed out of the middle of a value, preventing the overall value from being destroyed}}
def disableDtor(var x: MoreComplexExample):
    x.mem^.consume()


def fieldConsumeError(
    var w: MoreComplexExample,  # expected-note {{'w' declared here}}
    # expected-error @+1 {{field 'x.mem' destroyed out of the middle of a value, preventing the overall value from being destroyed}}
    var x: MoreComplexExample,
    var y: MoreComplexExample,
    var z: MoreComplexExample,  # expected-note {{'z' declared here}}
):
    x.mem^.consume()

    # This is ok because we replace the mem field.
    y.mem^.consume()

    y.mem = MemExample()

    z.mem^.consume()
    z.mem^.consume()  # expected-error {{use of uninitialized value 'z.mem'}}
    z.mem = MemExample()

    w.mem^.consume()
    use(w)  # expected-error {{use of uninitialized value 'w.mem'}}

    # expected-warning @+2 {{assignment to 'twoRegsRP' was never used; assign to '_' instead?}}
    # expected-error @+1 {{field 'twoRegsRP.reg1' destroyed out of the middle of a value, preventing the overall value from being destroyed}}
    var twoRegsRP = TwoRegsRP()
    twoRegsRP.reg1^.consume()

    var single1 = MemExample()  # expected-note {{'single1' declared here}}
    single1^.consume()
    _ = single1  # expected-error {{use of uninitialized value 'single1'}}


# https://github.com/modularml/modular/issues/15404
struct SimpleStructNoDtor(Movable where False):
    def __init__(out self):
        pass


def consume(var x: SimpleStructNoDtor):
    pass


def issue15404():
    var c = SimpleStructNoDtor()  # expected-note {{'c' declared here}}
    consume(c^)
    consume(c^)  # expected-error {{use of uninitialized value 'c'}}


def consume_register(var x: RegExample):
    pass


def use_after_owned_register_call():
    var resource = RegExample()  # expected-note {{'resource' declared here}}
    consume_register(resource^)
    consume_register(resource^)  # expected-error {{use of uninitialized value 'resource'}}


@fieldwise_init
struct SP[n: Int](Movable where False):
    pass


def test_no_unused_warning() -> Int:
    # expected-warning @+1 {{assignment to 's' was never used; assign to '_' instead?}}
    var s = SP[2]()
    # This is syntactically a use, but n is a parameter, so the warning does show up.
    return s.n


struct TestUnused[T: RPTTrait](TrivialRegisterPassable):
    var thing: Self.T

    def __init__(out self, xyz: Self):
        var other = xyz  # should not warn about dead store.
        self.thing = other.thing
        _ = self.thing


trait RPTTrait(TrivialRegisterPassable):
    pass


##===----------------------------------------------------------------------===##
# incorrect warnings
##===----------------------------------------------------------------------===##


# Consumption of struct works only on definition of __deinit__
# https://github.com/modular/mojo/issues/734
struct StructWithNoDel(Movable where False):
    var x: Int

    @implicit
    def __init__(out self, a: Int):
        self.x = a


def take(var x: StructWithNoDel):
    pass


def testStructWithNoDel():
    var l = StructWithNoDel(100)
    # expected-error @below {{value 'l' cannot be consumed, because 'l.x' is used later}}
    take(l^)
    l.x = 10


# expected-note @+1 {{'x' declared here}}
def inout_restored_at_throw(mut x: MemExample) raises:
    # x is uninit after this point, needs to be restored if an
    # error is thrown.
    x^.consume()
    raise Error()  # expected-error {{use of uninitialized value 'x'}}


# Invalid error field 'w.x.y' destroyed out of the middle of a value, preventing the overall value from being destroyed
# https://github.com/modular/mojo/issues/1535
@fieldwise_init
struct NestedInt(ImplicitlyCopyable):
    var y: Int


@fieldwise_init
struct WrapperNestedInt(Movable where False):
    var x: NestedInt


@fieldwise_init
struct TrivialRange(Iterator, TrivialRegisterPassable):
    comptime Element = Int

    def __iter__(self) -> Self:
        return self

    def __next__(mut self) raises StopIteration -> Int:
        return 1

    def __len__(self) -> Int:
        return 1


def testWrapperNestedInt():
    var w = WrapperNestedInt(NestedInt(0))
    for _ in TrivialRange():
        w.x.y = 0


# ===----------------------------------------------------------------------=== #
# More complex references
# ===----------------------------------------------------------------------=== #


def testConditionalImmut(cond: __mlir_type.`!kgen.scalar<bool>`):
    var a = MemExample()
    var b: MemExample  # expected-note {{'b' declared here}}

    var aptr = Pointer(to=a)
    # expected-error @+1 {{use of uninitialized value 'b'}}
    var bptr = Pointer(to=b)
    var cptr = aptr if cond else bptr

    cptr[].noop()


def testConditionalMut(cond: __mlir_type.`!kgen.scalar<bool>`):
    var a = MemExample()
    var b: MemExample  # expected-note {{'b' declared here}}

    # expected-error @+1 {{use of uninitialized value 'b'}}
    var cptr = Pointer(to=a) if cond else Pointer(to=b)
    cptr[] = MemExample()


# CheckLifetimes cannot call MemExample.__deinit__ because 'self' is in the default
# address space.
def bad_addr_space[
    addr_space: AddressSpace
](ptr: Pointer[mut=True, MemExample, address_space=addr_space, ...]):
    # expected-error @+1 {{cannot destroy value in non-default address space}}
    _ = __unsafe_assume_referent_lifetime[
        __mlir_attr.`#lit.referent_lifetime_mode<take_ownership>`
    ](ptr._mlir_value)


# Returning a reference to the caller's stack.
# https://github.com/modularml/modular/issues/38421
# This is valid to declare...
def return_owned_arg_ref(var x: String) -> Pointer[String, origin_of(x)]:
    return Pointer(to=x)


def test38421():
    # this is getting a reference to the expression temporary for the string.
    # expected-note @+1 {{'(expression temporary)' declared here}}
    var reference = return_owned_arg_ref("abc")

    # This is an error since the rvalue temp slot is uninitialized here.
    # expected-error @+1 {{use of uninitialized value '(expression temporary)'}}
    _ = reference[].__len__()


@fieldwise_init
struct MovableStuff(Movable):
    pass


# ===----------------------------------------------------------------------=== #
# Computed LValues
# ===----------------------------------------------------------------------=== #


def get_inout_ref(mut x: String) -> ref[x] String:
    return x


struct StrArray(Movable where False):
    def __getitem__(self, x: Int) -> String:
        return String()

    def __setitem__(mut self, x: Int, var value: String):
        pass


def test_inout_ref(mut v: StrArray, i: Int):
    # expected-note @below {{'(expression temporary)' declared here}}
    # expected-error @below {{use of uninitialized value '(expression temporary)'}}
    var r = Pointer(to=get_inout_ref(v[i]))

    _ = r[]


def test_uninit_store_trivial():
    var example = TrivialAggregate()
    example.a = 1
    # expected-warning @+1 {{assignment to 'example.b' was never used}}
    example.b = 2


def test_owned_warning(var arg: TrivialAggregate):
    # expected-warning @+1 {{assignment to 'arg' was never used}}
    arg = TrivialAggregate()


struct TrivialAggregate(TrivialRegisterPassable):
    var a: Int
    var b: Int

    def __init__(out self):
        self.a = 0
        self.b = 0


struct MemoryOutFields:
    var a: Int
    var b: Int

    def __init__(out self):
        # expected-warning @+1 {{assignment to 'self.a' was never used}}
        self.a = 1
        self.a = 2
        self.b = 3

    def __init__(out self, used: Bool):
        self.a = 1
        use(self.a)
        self.a = 2
        self.b = 3

    def __init__(out self, condition: Bool, marker: Int):
        self.a = 1
        if condition:
            use(self.a)
        self.a = 2
        self.b = marker

    def update(mut self):
        # expected-warning @+1 {{assignment to 'self.a' was never used}}
        self.a = 1
        self.a = 2


struct RegisterOutFields(TrivialRegisterPassable):
    var a: Int
    var b: Int

    def __init__(out self):
        # expected-warning @+1 {{assignment to 'self.a' was never used}}
        self.a = 1
        self.a = 2
        self.b = 3


def named_memory_out(out result: MemoryOutFields):
    result = MemoryOutFields()
    # expected-warning @+1 {{assignment to 'result.a' was never used}}
    result.a = 1
    result.a = 2


def named_register_out(out result: RegisterOutFields):
    result = RegisterOutFields()
    # expected-warning @+1 {{assignment to 'result.a' was never used}}
    result.a = 1
    result.a = 2


def mutable_argument_overwrite(mut result: MemoryOutFields):
    # expected-warning @+1 {{assignment to 'result.a' was never used}}
    result.a = 1
    result.a = 2


def mutable_register_argument_overwrite(mut result: RegisterOutFields):
    # expected-warning @+1 {{assignment to 'result.a' was never used}}
    result.a = 1
    result.a = 2


def mutable_argument_used(mut result: MemoryOutFields, condition: Bool):
    result.a = 1
    if condition:
        use(result.a)
    result.a = 2


def mutable_argument_whole_value(mut result: MemoryOutFields):
    result = MemoryOutFields()
    result = MemoryOutFields()


def mutable_argument_underscored(mut _result: MemoryOutFields):
    # expected-warning @+1 {{assignment to '_result.a' was never used}}
    _result.a = 1
    _result.a = 2


def underscored_out(out _result: MemoryOutFields):
    _result = MemoryOutFields()
    # expected-warning @+1 {{assignment to '_result.a' was never used}}
    _result.a = 1
    _result.a = 2


def underscored_register_out(out _result: RegisterOutFields):
    _result = RegisterOutFields()
    # expected-warning @+1 {{assignment to '_result.a' was never used}}
    _result.a = 1
    _result.a = 2


def explicit_result_name(out __result__: MemoryOutFields):
    __result__ = MemoryOutFields()
    # expected-warning @+1 {{assignment to '__result__.a' was never used}}
    __result__.a = 1
    __result__.a = 2


def explicit_register_result_name(out __result__: RegisterOutFields):
    __result__ = RegisterOutFields()
    # expected-warning @+1 {{assignment to '__result__.a' was never used}}
    __result__.a = 1
    __result__.a = 2


struct ReadOnDestroy:
    var a: Int

    def __init__(out self):
        self.a = 0

    def __deinit__(deinit self):
        use(self.a)


struct OutWithDestructor:
    var field: ReadOnDestroy

    def __init__(out self):
        self.field = ReadOnDestroy()
        self.field.a = 1
        self.field = ReadOnDestroy()

    def update(mut self):
        self.field.a = 1
        self.field = ReadOnDestroy()


def param_for_merge_diagnostic():
    # NOTE: shouldn't produce a "unused store" warning.
    var array_ptr = Int()

    comptime for _ in TrivialRange():
        _ = array_ptr._mlir_value


def raises_ret_int() raises -> Int:
    return 4


def test_trivial_consume():
    var outshape: Int  # expected-note {{'outshape' declared here}}
    try:
        outshape = raises_ret_int()
    except:
        pass

    # expected-error @+1 {{use of uninitialized value 'outshape'}}
    _ = outshape


def test_unused_var(mut mut_arg: Int):
    # expected-warning @+1 {{assignment to 'x' was never used; assign to '_' instead?}}
    var x: Int = 0

    # expected-warning @+1 {{variable 'y' was never used, remove it?}}
    var y: Int

    # expected-warning @+1 {{ref 'z' was never used, remove it?}}
    ref z = mut_arg


@fieldwise_init
struct LinearType(
    Deinitable where False else "Use `consume() method` to finalize",
    Movable where False,
):
    def consume(deinit self):
        pass

    def use(self):
        pass


def test_materialized_linear():
    var tok: LinearType
    # expected-warning @+1 {{assignment to 'tok' was never used}}
    __mlir_op.`lit.materialize_into`[value=LinearType()](
        __get_mvalue_as_litref(tok)
    )
    __mlir_op.`lit.materialize_into`[value=LinearType()](
        __get_mvalue_as_litref(tok)
    )
    tok^.consume()


def test_used_materialized_linear():
    var tok: LinearType
    __mlir_op.`lit.materialize_into`[value=LinearType()](
        __get_mvalue_as_litref(tok)
    )
    # expected-error @+1 {{'tok' abandoned without being explicitly destroyed}}
    tok.use()


def do_something() raises:
    pass


def test_linear_type() raises:
    var tok1 = LinearType()

    # expected-error @+1 {{'tok1' abandoned without being explicitly destroyed: Use `consume() method` to finalize}}
    tok1.use()

    # MOCO-2275: Poor error when raises interacts with @explicit_destroy type
    var tok2 = LinearType()
    # expected-error @below {{'tok2' abandoned without being explicitly destroyed: Use `consume() method` to finalize}}
    # expected-note @below {{value was not consumed when an error is thrown}}
    do_something()

    tok2^.consume()


def test_linear_no_return_complex_lifetime(
    a: LinearType, mut b: LinearType, mut c: LinearType
):
    _ = a
    b^.consume()
    abort()  # Doesn't require 'a' or 'c' to be destroyed.


# Hard case for conditional lifetime analysis on abort.  This should compile.
struct ReducedVariant(Deinitable where False, Movable where False):
    var _storage: ReducedStorage

    def take[T: Movable](deinit self, cond: Bool) -> T:
        if cond:
            abort()
        return self._storage^.take[T]()


struct ReducedStorage(Deinitable where False, Movable where False):
    def take[U: Movable](deinit self) -> U:
        abort()


struct ConditionallyLinearType[T: AnyType](
    Deinitable where conforms_to(T, Deinitable) else (
        "This needs explicit destruction when T isn't linear"
    ),
    Movable where False
):
    # var data: Self.T

    def __init__(out self):
        pass

    def use(self):
        pass

    def __deinit__(deinit self) where conforms_to(Self.T, Deinitable):
        pass  # self.data^.__deinit__()


def testConditionallyLinearType():
    var c = ConditionallyLinearType[String]()
    c.use()

    var d = ConditionallyLinearType[LinearType]()
    # expected-error @+1 {{'d' abandoned without being explicitly destroyed: This needs explicit destruction when T isn't linear}}
    d.use()


# ===----------------------------------------------------------------------=== #
# Trait-bound fields
# ===----------------------------------------------------------------------=== #


struct Pair[T: Movable & Deinitable](Movable):
    var first: Self.T
    var second: Self.T

    def __init__(out self, var first: Self.T, var second: Self.T):
        self.first = first^
        self.second = second^


def sink[T: AnyType](x: T):
    pass


def test_trait_bound_field():
    # @expected-error @below {{field '(expression temporary).first' destroyed out of the middle of a value, preventing the overall value from being destroyed}}
    var r = Pair[List[Int]](List[Int](), List[Int]()).first^
    # To prevent optimization/warning on unused object
    sink(r)


# ===----------------------------------------------------------------------=== #
# Origin subtree views
# ===----------------------------------------------------------------------=== #
#
# Subtree origins (x~) abstract over "some reference rooted within this owner"
# without pinning the exact interior path.

struct ListPair:
    var left: List[Int]
    var right: List[Int]

    def __init__(out self):
        self.left = List[Int]()
        self.right = List[Int]()

    # Returning a ref with a subtree origin should be allowed when the returned
    # reference is rooted somewhere under the owner.
    def get_left_erased(ref self) -> ref[origin_of(self).subtree] List[Int]:
        return self.left


# This function coerces a ref to a subtree based on the specified base.
def get_subtree_ref[T: AnyType, //, subtree_root: Origin](ref [subtree_root.subtree] x: T)
  -> ref[subtree_root.subtree] T:
    return x

def test_subtree_return_borrow():
    var pair = ListPair()
    ref r = pair.get_left_erased()
    use(get_subtree_ref[origin_of(pair)](r))

    # A precise interior ref should coerce to a wider subtree view of the same
    # owner (list["element"] <: ~list).
    var list = List[Int]()
    ref elt = list[0]
    use(get_subtree_ref[origin_of(list)](elt))

# Mutating the owner should invalidate live refs passed through subtree views.
def test_subtree_invalidation_on_mutation():
    var list = List[Int]()
    ref elt = list[0]
    ref elt_erased = get_subtree_ref[origin_of(list)](elt)
    use(elt_erased)
    list.append(42)  # expected-note {{origin was invalidated here}}
    # expected-error @+1 {{use of invalidated interior reference 'origin_of(list).subtree'}}
    use(elt_erased)

# Read-only use of the owner should not invalidate interior refs.
def test_subtree_survives_readonly_access():
    var list = List[Int]()
    ref erased_elt = get_subtree_ref[origin_of(list)](list[0])
    _ = list.__len__()
    use(erased_elt)

# Field-sensitive: mutating one field should not invalidate refs rooted under
# a sibling field, even when passed to a ~pair.left API.
def test_subtree_field_scoped_invalidation():
    var pair = ListPair()
    ref left_elt = get_subtree_ref[origin_of(pair.left)](pair.left[0])
    ref right_elt = get_subtree_ref[origin_of(pair.right)](pair.right[0])
    pair.left.append(1)  # expected-note {{origin was invalidated here}}
    # expected-error @+1 {{use of invalidated interior reference 'origin_of(pair.left).subtree'}}
    use(left_elt)
    # This is ok.
    use(right_elt)

def test_simple_subtree_mut_invalidation(var collection: List[Int]):
    ref x = get_subtree_ref[origin_of(collection).subtree](collection[4])
    x += 1 # expected-note {{origin was invalidated here}}
    x += 1  # expected-error {{use of invalidated interior reference 'origin_of(collection).subtree'}}

def get_raising(var list: List[Int]) raises -> ref [origin_of(list).subtree] Int:
    return list[0]

struct ListAndInt:
    var list: List[Int]
    var anotherInt: Int

    # This can return a reference into list and also a reference to anotherInt.
    def get_someint(ref self, cond: Bool) -> ref[origin_of(self).subtree] Int:
        if cond:
            return self.list[4]
        else:
            return self.anotherInt

def test_complex_subtree_mut_invalidation(var list_and_int: ListAndInt):
    ref r1 = list_and_int.get_someint(True)
    r1 += 1  # Can mutate this.

    ref r2 = list_and_int.get_someint(True)
    list_and_int.list.append(1) # expected-note {{origin was invalidated here}}
    use(r2) # expected-error {{use of invalidated interior reference 'origin_of(list_and_int).subtree'}}

def test_complex_subtree_mut_invalidation_2(var list_and_int: ListAndInt):
    ref r1 = list_and_int.get_someint(False)
    list_and_int.anotherInt += 1 # expected-note {{origin was invalidated here}}
    use(r1) # expected-error {{use of invalidated interior reference 'origin_of(list_and_int).subtree'}}

struct MiniDict:
    @__unsafe_nested_origins_read_only
    def __getitem__(ref self, idx: String) raises String -> ref[origin_of(self).subtree] String:
        raise ""

def use_two_strings(a: String, b: String): pass

def test_control_flow_invalidation(var d : MiniDict) raises:
  var str = ""
  ref entry = d[str]
  use_two_strings(d[entry], entry)


# MOCO-5529: nested loops between a field move and its reassignment are fine
# (see ownership_cf.mojo), but a path that never reaches the reassignment still
# has to destroy the whole value.
def field_move_before_nested_infinite_loop(var x: MoreComplexExample):
    # expected-error @below {{value 'x.mem' cannot be consumed, because 'x' is used later}}
    x.mem^.consume()
    for _ in TrivialRange():
        while True:
            pass
    x.mem = MemExample()
    use(x)


# MOCO-4908: a use on a path ending in a no-return call is a real use, so no
# "never used" warning fires.
def use_only_before_noreturn(n: Int, flag: Bool):
    var v = n
    if flag:
        use(v)
        abort()


def make_string_for_emplacement() raises -> String:
    return "value"


def emplacement_requires_live_pointee_on_error(
    p: Pointer[String, MutUnsafeUntrackedOrigin],
) raises:
    # expected-note @below {{'(reference value)' declared here}}
    __unsafe_assume_referent_lifetime[
        __mlir_attr.`#lit.referent_lifetime_mode<initialize>`
        # expected-error @below {{use of uninitialized value '(reference value)'}}
    ](p._mlir_value) = make_string_for_emplacement()
