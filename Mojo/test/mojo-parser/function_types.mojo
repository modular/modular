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
# RUN: %parse-mojo-isolated %s -split-input-file | FileCheck %s


@fieldwise_init
struct MemType(ImplicitlyCopyable):
    pass


struct ParamType[p: Int](TrivialRegisterPassable):
    pass


def generic_func[T: AnyType, U: AnyType](x: T, y: U) -> T:
    pass


def generic_func[T: AnyType](x: T):
    pass


def overloaded() -> Int:
    pass


def overloaded(x: Int):
    pass


@fieldwise_init
struct RegParam[a: Int](ImplicitlyCopyable, RegisterPassable):
    def foo[b: Int](self, c: Int) -> Self:
        return self

    def baz[x: Int, y: ParamType[x]](self):
        pass

    def shadow[b: Int](self):
        pass

    def bar[x: Int, y: Int](self, z: ParamType[x]) -> ParamType[y]:
        pass


def unbound_foo[T: AnyType, b: Int](self: T, c: Int) -> T:
    pass


def unbound_baz[T: AnyType, x: Int, y: ParamType[x]](self: T):
    pass


def unbound_shadow[T: AnyType, b: Int](self: T):
    pass


def unbound_bar[
    T: AnyType, x: Int, y: Int
](self: T, z: ParamType[x]) -> ParamType[y]:
    pass


def take[T: AnyType](var x: T, var y: Int):
    pass


def take_int(var x: Int, var y: Int):
    pass


# CHECK-LABEL: lit.fn @"test_conversion
def test_conversion[p: Int](x: Int):
    # CHECK-NEXT: = <rebind(:{{.*}}[[CONVERTER1:@"[^"]*"]]<:!AnyType *(0,0), {{.*}}rebind({{.*}}generic_func{{.*}}<:!AnyType *(0,0), :!AnyType !Int{{.*}}>
    comptime f1: def[X: AnyType](X, Int) thin -> X = generic_func[U=Int, ...]


struct defAdapter[In: AnyType, Out: AnyType](Movable where False):
    var func: def(Self.In) thin -> Self.Out

    def __init__(out self: Self, f: def(Self.In) thin -> Self.Out):
        self.func = f


def mem_to_int(value: MemType) -> Int:
    return 43


def int_to_mem(value: Int) -> MemType:
    return MemType()


def int_to_int(value: Int) -> Int:
    return value


def mem_to_mem(value: MemType) -> MemType:
    return value


def test_fn_adapter():
    var str_to_int = defAdapter(mem_to_int)
    var int_to_str = defAdapter(int_to_mem)
    var int_to_int = defAdapter(int_to_int)
    var string_to_string = defAdapter(mem_to_mem)


struct DependentParam[a: Int, //, b: RegParam[a]](RegisterPassable):
    pass


def crazy_signature[
    T: AnyType, a: Int, b: Int, p: RegParam[a]
](c: DependentParam[p], x: T) -> RegParam[b]:
    pass


def test_crazy_bind[a: Int, b: Int]():
    comptime f: def[p: RegParam[a]](DependentParam[p], Int) thin -> RegParam[
        b
    ] = crazy_signature[Int, a, b, _]


def take_mut(mut x: Int):
    pass


def test_mut_fp():
    var a: def(mut x: Int) thin -> None = take_mut
    # Shouldn't need arg name.
    var b: def(mut: Int) thin -> None = take_mut
    var c: def(Int) thin -> Int = int_to_int
    # thin and abi(.c) can appear together on a function type, in either order.
    var d: def(Int) thin abi(.c) -> Int
    var e: def(Int) abi(.c) thin -> Int


# // -----


struct ParamType[p: Int](TrivialRegisterPassable):
    pass


def generic_func[T: AnyType, U: AnyType](x: T, y: U) -> T:
    pass


# CHECK-LABEL: lit.fn @"test_conversion
def test_conversion[p: Int](x: Int):
    # CHECK-NEXT: <<"X": !AnyType>[1](!lit.struct<#ParamType <:!Int p>>, !lit.ref<:!AnyType *(0,0), imm *[0,0]> imm_mem, |) -> !lit.struct<#ParamType <:!Int p>>
    # CHECK-SAME: [[CONVERTER3:@"[^"]*"]]<:!Int p, :!AnyType *(0,0), :
    comptime f4: def[X: AnyType](ParamType[p], X) thin -> ParamType[
        p
    ] = generic_func[ParamType[p], ...]


# CHECK: lit.fn {{.*}}<[""]_0: !Int, [""]_1: !AnyType, [""]callee: {{.*}}>[{{.*}}](%0[*""]: !lit.struct<#ParamType <:!Int _0>>
# CHECK-SAME: %1[*""]: !lit.ref<:!AnyType _1,


# // -----


def raises_func[T: AnyType](x: T) raises:
    pass


# CHECK-LABEL: lit.fn @"test_conversion
def test_conversion[p: Int](x: Int):
    # CHECK: f5{{.*}}def(::SIMD[DType.int, 1]) raises thin -> None|def(x: ::SIMD[DType.int, 1]) raises thin -> None
    comptime f5: def(Int) thin raises -> None = raises_func[Int]


# CHECK: lit.fn @"def(::SIMD[DType.int, 1]) raises thin -> None|def(x: ::SIMD[DType.int, 1]) raises thin -> None
# CHECK: [[TMP:%.*]] = lit.ref.immut
# CHECK: [[RESULT_TMP:%.*]] = lit.var.decl "__call_result_tmp__"
# CHECK: call{{.*}}([[TMP]], %1, [[RESULT_TMP]])


# // -----


def generic_func[T: AnyType, U: AnyType](x: T, y: U) -> T:
    pass


# CHECK-LABEL: lit.fn @"test_conversion
def test_conversion[p: Int](x: Int):
    # CHECK-NEXT: = <rebind(:{{.*}}[[CONVERTER0:@"[^"]*"]]<:!AnyType *(0,0), {{.*}}rebind({{.*}}generic_func{{.*}}<:!AnyType !Int{{.*}}, :!AnyType *(0,0)>
    comptime f0: def[X: AnyType](Int, X) thin -> Int = generic_func[Int, ...]


# CHECK: lit.fn [[CONVERTER0]]<[""]_0: !AnyType, [""]callee: !lit.generator<<!AnyType>[3](
# CHECK-SAME: !lit.ref<!Int, imm *[0,0]> imm_mem,
# CHECK-SAME: !lit.ref<:!AnyType *(0,0), imm *[0,1]> imm_mem,
# CHECK-SAME: ?, "__result__": !lit.ref<!Int, mut *[0,2]> byref_result) -> !kgen.none>
# CHECK-SAME: [imm [[LT:\*"0_unnamed`"]]](
# CHECK-SAME: %0[*""]: !Int, %1[*""]: !lit.ref<:!AnyType _0, imm [[LT]]> imm_mem) -> !Int always_inline_no_debug
# CHECK-SAME: thunkKey
# CHECK-NEXT:   [[ANON:%.*]] = lit.var.decl "anonymous*" synth : !lit.ref<!Int,
# CHECK-NEXT:   lit.ref.store %0, [[ANON]]
# CHECK-NEXT:   [[IMM:%.*]] = lit.ref.immut [[ANON]]
# CHECK-NEXT:   [[RESULT:%.*]] = lit.var.decl "__call_result_tmp__"
# CHECK-NEXT:   lit.call[{{.*}}bind_params(:{{.*}} callee, :!AnyType _0)][{{.*}}]([[IMM]], %1, [[RESULT]])
# CHECK-NEXT:   [[REG:%.*]] = lit.load.consume [[RESULT]]
# CHECK-NEXT:   return [[REG]]


# // -----


struct MemType:
    pass


def read_ship_fn(imm x: MemType):
    ...


# We can convert from def(imm MemType)->None to def(mut MemType)->None but not
# vice versa (see TTSMFS).
comptime mut_ship_fn_alias: def(mut MemType) thin -> None = read_ship_fn

# Make sure the thunk was generated
# CHECK-LABEL: lit.fn @"def(mut function_types::MemType) thin -> None|def(x: function_types::MemType) thin -> None|
# CHECK: {{.*}} = lit.call tail[{{.*}}callee][muttoimm {{.*}}](


# // -----


# `imm` marks an argument as an immutable reference; it supports the same
# implicit conversion to `mut` (via a thunk) as the explicit convention above.

struct MemType:
    pass


def imm_ship_fn(imm x: MemType):
    ...


comptime mut_ship_fn_alias_from_imm: def(mut MemType) thin -> None = imm_ship_fn

# Make sure the thunk was generated
# CHECK-LABEL: lit.fn @"def(mut function_types::MemType) thin -> None|def(x: function_types::MemType) thin -> None|
# CHECK: {{.*}} = lit.call tail[{{.*}}callee][muttoimm {{.*}}](


# // -----


# CHECK-LABEL: lit.fn @"decorated_nested_origins_read_only
# CHECK-SAME: nested_origin_access(3)
@__unsafe_nested_origins_read_only
def decorated_nested_origins_read_only(x: Int):
    pass


# CHECK-LABEL: lit.fn @"decorated_nested_origins_read_none
# CHECK-SAME: nested_origin_access(4)
@__unsafe_nested_origins_read_none
def decorated_nested_origins_read_none(x: Int):
    pass


# CHECK-LABEL: lit.fn @"explicit_nested_origins_read_only
# CHECK-SAME: nested_origin_access(3)
def explicit_nested_origins_read_only(x: Int)
    __accesses("__unsafe_nested_origins_read_only"):
    pass


# CHECK-LABEL: lit.fn @"explicit_nested_origins_read_none
# CHECK-SAME: nested_origin_access(4)
def explicit_nested_origins_read_none(x: Int)
    __accesses("__unsafe_nested_origins_read_none"):
    pass


# CHECK-LABEL: lit.fn @"span_length
# CHECK-SAME: no_nested_origin_access
def span_length[origin: MutOrigin](
    span: Span[Int, origin],
) -> Int __accesses(nested_origins=Span[Int, origin].len_nested_access):
    return len(span)


# CHECK-LABEL: lit.fn @"sized_length
# CHECK-SAME: nested_origin_access({{.*}}len_nested_access
def sized_length[T: Sized](
    value: T,
) -> Int __accesses(nested_origins=T.len_nested_access):
    return len(value)


# CHECK-LABEL: lit.fn @"refined_origin_accesses
# CHECK-SAME: accesses[mut *[0,0]: [muttoimm *[0,0]], mut *[0,1]: []]
def refined_origin_accesses(mut x: Int, mut y: Int) __accesses(imm x, none y):
    pass


# CHECK-LABEL: lit.fn @"multiline_refined_origin_accesses
# CHECK-SAME: accesses[mut=#lit.struct.extract<:!Bool *(0,0), "_mlir_value">, *(0,1): [],
# CHECK-SAME: mut *[0,0]: [muttoimm *[0,0]]]
def multiline_refined_origin_accesses[origin: Origin](
    ref[origin] value: Int, mut other: Int
) __accesses(
    none value,
    imm other,
):
    pass


comptime RefinedOriginAccesses = def(
    mut x: Int, mut y: Int
) thin __accesses(imm x, none y)


struct RefinedAccessCarrier[origin: Origin]:
    var ptr: Pointer[Int, Self.origin]

    def __init__(
        out self, ptr: Pointer[Int, Self.origin]
    ) __accesses(none Self.origin):
        self.ptr = ptr

    def through_value(self) __accesses(none self.origin):
        pass

    def through_type(self) __accesses(none Self.origin):
        pass


# The argument's immutable convention does not constrain its embedded origin.
def mutable_embedded_origin_is_not_argument_storage[
    origin: Origin[mut=True]
](
    value: RefinedAccessCarrier[origin],
) __accesses(mut origin):
    pass

# Preserve the receiver's origin contract after specializing `Self.origin`.
def call_refined_receiver_access[origin: Origin](
    value: RefinedAccessCarrier[origin],
):
    value.through_type()

# CHECK-LABEL: lit.fn @"refined_explicit_origin
# CHECK-SAME: accesses[mut=#lit.struct.extract<:!Bool *(0,0), "_mlir_value">, *(0,1):
# CHECK-SAME: [imm (mutcast mut=#lit.struct.extract<:!Bool *(0,0), "_mlir_value">, *(0,1))]]
def refined_explicit_origin[origin: Origin](
    ptr: Pointer[Int, origin]
) __accesses(imm origin):
    pass


# CHECK-LABEL: lit.fn @"shared_explicit_origin_access
# CHECK-SAME: accesses[mut=#lit.struct.extract<:!Bool *(0,0), "_mlir_value">, *(0,1): []]
def shared_explicit_origin_access[origin: Origin](
    ref[origin] lhs: Int, ref[origin] rhs: Int
) __accesses(none origin):
    pass


def duplicate_refined_origins[lhs_origin: Origin, rhs_origin: Origin](
    lhs: Pointer[Int, lhs_origin], rhs: Pointer[Int, rhs_origin]
) __accesses(none lhs_origin, none rhs_origin):
    pass


def specialize_duplicate_refined_origins[origin: Origin](
    lhs: Pointer[Int, origin], rhs: Pointer[Int, origin]
):
    # Identical access sets remain valid when distinct parameters alias after
    # specialization.
    duplicate_refined_origins(lhs, rhs)


struct RefinedAccessPoint:
    var x: Int
    var y: Int


struct NestedRefinedAccessPoint:
    var point: RefinedAccessPoint


def refined_field_accesses(
    mut point: RefinedAccessPoint
) __accesses(mut point.x, imm point.y):
    pass


def parenthesized_refined_field_access(
    mut nested: NestedRefinedAccessPoint
) __accesses(imm (nested.point).x):
    pass


# CHECK-LABEL: lit.fn @"refined_element_access
# CHECK-SAME: [idx
def refined_element_access[origin: Origin, index: Int](
    ref[origin._get_element[index]] value: Int
) __accesses(imm origin._get_element[index]):
    pass


def refined_read(mut point: RefinedAccessPoint) __accesses(imm point):
    pass


def refined_no_access(mut point: RefinedAccessPoint) __accesses(none point):
    pass


def refined_read_x(
    mut point: RefinedAccessPoint
) __accesses(imm point.x):
    pass


def refined_mut_x_read_y(
    mut point: RefinedAccessPoint
) __accesses(mut point.x, imm point.y):
    pass


def test_refined_access_function_conversions():
    # A narrower access contract can substitute for a wider one.
    comptime read_as_unrestricted: def(
        mut point: RefinedAccessPoint
    ) thin = refined_read
    comptime none_as_read: def(
        mut point: RefinedAccessPoint
    ) thin __accesses(imm point) = refined_no_access
    comptime field_as_whole: def(
        mut point: RefinedAccessPoint
    ) thin __accesses(imm point) = refined_read_x
    # Field refinements can substitute for the unrestricted mutable contract.
    comptime fields_as_unrestricted: def(
        mut point: RefinedAccessPoint
    ) thin = refined_mut_x_read_y
    # Each field is checked independently, so readonly y satisfies readwrite y.
    comptime fields_narrow_capability: def(
        mut point: RefinedAccessPoint
    ) thin __accesses(
        mut point.x, mut point.y
    ) = refined_mut_x_read_y


def constrained_nested_origins_read_only[N: Int](x: Int) where N > 0 __accesses(
    "__unsafe_nested_origins_read_only"
):
    pass


comptime ConstrainedNestedOriginsReadOnly = def[N: Int](
    Int
) thin -> None where N > 0 __accesses(
    "__unsafe_nested_origins_read_only"
)


def test_nested_origins_read_only_function_conversions():
    # A function with the read-only promise converts to an unrestricted type.
    comptime unrestricted: def(Int) thin = decorated_nested_origins_read_only
    comptime unrestricted_none: def(Int) thin = decorated_nested_origins_read_none
    # Callers see the same permission for both checked and unchecked promises.
    comptime decorated: def(Int) thin __accesses(
        nested_origins=.read_only
    ) = decorated_nested_origins_read_only
    comptime explicit: def(Int) thin __accesses(
        "__unsafe_nested_origins_read_only"
    ) = explicit_nested_origins_read_only
    # No nested access is narrower than read-only access.
    comptime none_as_read_only: def(Int) thin __accesses(
        "__unsafe_nested_origins_read_only"
    ) = decorated_nested_origins_read_none
    comptime decorated_none: def(Int) thin __accesses(
        nested_origins=.read_none
    ) = decorated_nested_origins_read_none
    comptime explicit_none: def(Int) thin __accesses(
        "__unsafe_nested_origins_read_none"
    ) = explicit_nested_origins_read_none


# // -----


# Tests that we can infer a trait input-parameter (T here) from a
# caller-supplied def-parameter-value's (device_func) args (Int), see FSWSTA.


def infer_trait_T[T: AnyType, //, func: def(x: T) thin -> None]():
    pass


def device_func(i: Int):
    pass


# CHECK-LABEL: lit.fn @"test_infer_trait_T_to_Int()"
def test_infer_trait_T_to_Int():
    # CHECK: lit.call {{.*}}@"infer_trait_T{{.*}}"<:!AnyType !Int,
    infer_trait_T[device_func]()


# // -----


# Tests that we can infer the ArgTypes variadic parameter-value from an incoming
# function parameter-value's args (see IFAIAV).


def infer_variadic[
    ArgTypes: TypeList[Trait=AnyType, ...],
    //,
    func: def(* args: * ArgTypes) thin -> None,
]():
    pass


def device_func(i: Int, b: Bool):
    pass


# CHECK-LABEL: lit.fn @"test_infer_variadic()"
def test_infer_variadic():
    # CHECK: lit.call {{.*}}@"infer_variadic{{[^"]*}}"<
    # CHECK-SAME: :param_list<!AnyType> [!Int, !Bool]
    # CHECK-SAME: :!lit.generator<{{.*}}[1]("args": !lit.ref<!lit.struct<#VariadicPack <:!Bool {:scalar<bool> false}, :origin<false> *(0,0), :!lit.struct<#Origin <:!Bool {:scalar<bool> false}, :origin<false> *(0,0)>> *(0,1), :meta<!AnyType> !AnyType, :param_list<!AnyType> [!Int, !Bool], :!Bool {:scalar<bool> false}, :!lit.struct<#TypeList <:meta<!AnyType> !AnyType, :param_list<!AnyType> [!Int, !Bool]>> {}>>, imm *[0,0]> imm_mem|pack_vararg)
    infer_variadic[func=device_func]()


def infer_raising_variadic[
    ArgTypes: TypeList[Trait=AnyType, ...],
    //,
    func: def(*args: *ArgTypes) raises thin -> None,
]():
    pass


def raising_device_func(i: Int, b: Bool) raises:
    pass


# CHECK-LABEL: lit.fn @"test_infer_raising_variadic()"
def test_infer_raising_variadic():
    # CHECK: lit.call {{.*}}@"infer_raising_variadic{{[^"]*}}"<
    # CHECK-SAME: :param_list<!AnyType> [!Int, !Bool]
    infer_raising_variadic[func=raising_device_func]()


def infer_raising_variadic_kwargs[
    ArgTypes: TypeList[Trait=AnyType, ...],
    //,
    func: def(
        *args: *ArgTypes, var **kwargs: Int
    ) raises thin -> None,
]():
    pass


def raising_kwargs_device_func(
    i: Int, b: Bool, var **kwargs: Int
) raises:
    pass


# CHECK-LABEL: lit.fn @"test_infer_raising_variadic_kwargs()"
def test_infer_raising_variadic_kwargs():
    # CHECK: lit.call {{.*}}@"infer_raising_variadic_kwargs{{[^"]*}}"<
    # CHECK-SAME: :param_list<!AnyType> [!Int, !Bool]
    infer_raising_variadic_kwargs[func=raising_kwargs_device_func]()


def accepts_generic_variadic_return[
    ArgTypes: TypeList[Trait=AnyType, ...],
    RetType: AnyType,
    //,
    callee: def(* args: * ArgTypes) thin -> RetType,
]():
    pass


def forwards_none_returning_variadic[
    ArgTypes: TypeList[Trait=AnyType, ...],
    //,
    callee: def(* args: * ArgTypes) thin,
]():
    accepts_generic_variadic_return[callee]()


def none_returning(value: Int):
    _ = value


# Related to MOCO-4631.
# CHECK-LABEL: lit.fn @"test_forward_none_returning_variadic()"
def test_forward_none_returning_variadic():
    # CHECK: lit.call {{.*}}@"forwards_none_returning_variadic{{[^"]*}}"<
    forwards_none_returning_variadic[none_returning]()


# // -----


# More complicated tests that we can correctly map argument positions when doing
# function conversions between functions with different number of arguments
# (because variadics are involved).


def infer_trailing_variadic[
    ArgTypes: TypeList[Trait=AnyType, ...],
    //,
    func: def(a: Int, b: Bool, * args: * ArgTypes) thin -> None,
]():
    pass


def device_func_1(i: Int, b: Bool):
    pass


# CHECK-LABEL: lit.fn @"test_infer_empty_trailing_variadic()"
def test_infer_empty_trailing_variadic():
    # CHECK: lit.call {{.*}}@"infer_trailing_variadic{{[^"]*}}"<
    # CHECK-SAME: :param_list<!AnyType> []
    # CHECK-SAME: :!lit.generator<{{.*}}[1]("a": !Int, "b": !Bool, "args": !lit.ref<!lit.struct<#VariadicPack <:!Bool {:scalar<bool> false}, :origin<false> *(0,0), :!lit.struct<#Origin <:!Bool {:scalar<bool> false}, :origin<false> *(0,0)>> *(0,1), :meta<!AnyType> !AnyType, :param_list<!AnyType> [], :!Bool {:scalar<bool> false}, :!lit.struct<#TypeList <:meta<!AnyType> !AnyType, :param_list<!AnyType> []>> {}>>, imm *[0,0]> imm_mem|pack_vararg)
    infer_trailing_variadic[device_func_1]()


def device_func_2(i: Int, b: Bool, x: Int, y: Int, z: Int):
    pass


# CHECK-LABEL: lit.fn @"test_infer_nonempty_trailing_variadic()"
def test_infer_nonempty_trailing_variadic():
    # CHECK: lit.call {{.*}}@"infer_trailing_variadic{{[^"]*}}"<
    # CHECK-NOT: :param_list<!AnyType> []
    # CHECK-SAME: :param_list<!AnyType> [!Int, !Int, !Int]
    # CHECK-NOT: :param_list<!AnyType> []
    # CHECK-SAME: :!lit.generator<{{.*}}[1]("a": !Int, "b": !Bool, "args": !lit.ref<!lit.struct<#VariadicPack <:!Bool {:scalar<bool> false}, :origin<false> *(0,0), :!lit.struct<#Origin <:!Bool {:scalar<bool> false}, :origin<false> *(0,0)>> *(0,1), :meta<!AnyType> !AnyType, :param_list<!AnyType> [!Int, !Int, !Int], :!Bool {:scalar<bool> false}, :!lit.struct<#TypeList <:meta<!AnyType> !AnyType, :param_list<!AnyType> [!Int, !Int, !Int]>> {}>>, imm *[0,0]> imm_mem|pack_vararg)
    infer_trailing_variadic[device_func_2]()


# // -----

# Capture Arguments Into A Struct's Variadic (CAIASV)
# In this test, `compile` captures a given `func` parameter-value's arguments
# into an `ArgTypes` `kgen.variadic` (see IFAIAV), and then returns a struct
# that holds it as an input-parameter of its own.


def device_func(a: Int, b: Bool) -> Int:
    return 73


@fieldwise_init
struct DeviceFunction[*ArgTypes: TrivialRegisterPassable]:
    def call(self, *args: * Self.ArgTypes) -> Int:
        return 91


def compile[
    ArgTypes: TypeList[Trait=TrivialRegisterPassable, ...],
    //,
    func: def(* args: * ArgTypes) thin -> Int,
]() -> DeviceFunction[*ArgTypes]:
    return DeviceFunction[*ArgTypes]()


def main():
    var thing = compile[device_func]()
    var result1 = thing.call(42, True)


# // -----


# Tests that a function can hand a `def` param-ref to a struct's `def` param-decl,
# and inference correctly matches the `def`s against each other.


trait ZAnyRPTrait(TrivialRegisterPassable):
    pass


@fieldwise_init
struct DeviceFunction[
    Ts: TypeList[Trait=ZAnyRPTrait, ...],
    //,
    func: def(* args: * Ts) thin -> Int,
]:
    pass


def compile[
    ArgTypes: TypeList[Trait=ZAnyRPTrait, ...],
    //,
    func: def(* args: * ArgTypes) thin -> Int,
]() -> DeviceFunction[func]:
    pass


# // -----


# "GPU Function test": Tests that a callsite infers the variadic from the kernel
# function, and then allows/forces the incoming argument values to be implicitly
# converted to the right types.


trait ConvertibleToZInt:
    def to_zint(self) -> ZInt:
        ...


struct ZInt(ZAnyRPTrait):
    def __init__(out self):
        pass

    @implicit
    def __init__[C: ConvertibleToZInt](out self, c: C):
        var z: ZInt = c.to_zint()


trait ZAnyRPTrait(TrivialRegisterPassable):
    pass


def device_func(a: ZInt) -> Int:
    return 73


@fieldwise_init
struct DeviceFunction[*ArgTypes: ZAnyRPTrait]:
    def call(self, *args: * Self.ArgTypes) -> Int:
        return 91


@fieldwise_init
struct OriginalStruct(ConvertibleToZInt, Movable where False):
    def to_zint(self) -> ZInt:
        return ZInt()


def compile[
    ArgTypes: TypeList[Trait=ZAnyRPTrait, ...],
    //,
    func: def(* args: * ArgTypes) thin -> Int,
]() -> DeviceFunction[*ArgTypes]:
    return DeviceFunction[*ArgTypes]()


def main():
    var thing = compile[device_func]()
    var s = OriginalStruct()
    var result1 = thing.call(s)


# // -----

# Test FTAGPUF: Tests an advanced GPU-function-like case.
# More complicated version of the GPU function test (see FTGPUFT). Differences:
# - It has three arguments
# - It implicitly converts two arguments
# - One of them is generic (ZPointer)
# - The third argument (NDBuffer) needs no conversion
# - We also have a return type for the kernel because why not.
# - Uses implicit conformance (mostly because I'm not sure how to use explicit
#   conformance for the ZPointer one).
# TODO(MOCO-1106): This catches some problems at parse-time, but it uses a
# rebind below in one place, which only catches things at elaboration time.
# There are some tests elsewhere like this but that show it correctly catching
# incorrect calls, search FTAGPUF.


trait ConvertibleToZPointer:
    comptime Pointee: AnyType

    def to_zpointer(self) -> ZPointer[Self.Pointee]:
        ...


struct ZPointer[T: AnyType](GPUPassable):
    def __init__(out self):
        pass

    @implicit
    def __init__[C: ConvertibleToZPointer](out self, c: C):
        # TODO(MOCO-1106): If we can remove this rebind, we win. We'd need to
        # constrain C.Pointee=T somehow, or make ConvertibleToZPointer into a
        # generic trait instead of using an associated alias.
        # As it is, this won't catch incorrectly passing in a e.g.
        # ZDeviceBuffer[Int] into a ZPointer[Bool].
        var z: ZPointer[Self.T] = rebind[ZPointer[Self.T]](
            c.to_zpointer()
        )


trait ConvertibleToZTileTensor:
    def to_tensor(self) -> ZTileTensor:
        ...


struct ZTileTensor(GPUPassable):
    def __init__(out self):
        pass

    @implicit
    def __init__[C: ConvertibleToZTileTensor](out self, c: C):
        var z: ZTileTensor = c.to_tensor()


trait GPUPassable(TrivialRegisterPassable):
    pass


@fieldwise_init
struct DeviceFunction[*ArgTypes: GPUPassable]:
    def call(self, *args: * Self.ArgTypes) -> Int:
        return 91


@fieldwise_init
struct DeviceBuffer[T: AnyType](ConvertibleToZPointer, Movable where False):
    comptime Pointee: AnyType = Self.T

    def to_zpointer(self) -> ZPointer[Self.T]:
        return ZPointer[Self.T]()


@fieldwise_init
struct ManagedTileTensor(ConvertibleToZTileTensor, Movable where False):
    def to_tensor(self) -> ZTileTensor:
        return ZTileTensor()


# Never converted, the GPU just uses this one directly
@fieldwise_init
struct NDBuffer(GPUPassable):
    pass


def kernel(t: ZTileTensor, p: ZPointer[Int], n: NDBuffer) -> Int:
    return 73


def compile[
    ArgTypes: TypeList[Trait=GPUPassable, ...],
    //,
    func: def(* args: * ArgTypes) thin -> Int,
]() -> DeviceFunction[*ArgTypes]:
    return DeviceFunction[*ArgTypes]()


def main():
    var thing = compile[kernel]()
    var mtt = ManagedTileTensor()
    var db = DeviceBuffer[Int]()
    var ndb = NDBuffer()
    var result1 = thing.call(mtt, db, ndb)


# // -----

# Tests that variadic function thunks can handle memory types.


trait ZAnyMemType:
    pass


@fieldwise_init
struct ZMemType(ZAnyMemType, Movable where False):
    pass


@fieldwise_init
struct ZBool(ZAnyMemType, Movable where False):
    pass


def device_func(a: ZMemType, b: ZBool):
    pass


def enqueue[
    ArgTypes: TypeList[Trait=ZAnyMemType, ...],
    //,
    func: def(mut * args: * ArgTypes) thin -> None,
](*args: *ArgTypes):
    ...


# CHECK-LABEL: lit.fn @"do_thing
def do_thing(mut a: ZMemType, mut b: ZBool):
    # This checks that it:
    #  * Is calling enqueue
    #  * Is passing in the thunk (see that lit.generator's general shape)
    #  * Does a proper union of all the origins: imm { ... }
    #  * Also sends in the origin of the pack itself (the second origin parameter-value)
    # CHECK: lit.call {{.*}}@"enqueue{{[^"]*}}"[muttoimm *"anonymous*`2"]<:param_list<!ZAnyMemType_AnyType> [!ZMemType, !ZBool],
    # CHECK-SAME: :origin<false> {(mutcast mut *"a`"), (mutcast mut *"b`1")}
    # CHECK-SAME: {{.*}}: !lit.generator<[1]("args": !lit.ref<!lit.struct<#VariadicPack <:!Bool {:scalar<bool> false}, :origin<false> {(mutcast mut *"a`"), (mutcast mut *"b`1")}, :!lit.struct<#Origin <:!Bool {:scalar<bool> false}, :origin<false> {(mutcast mut *"a`"), (mutcast mut *"b`1")}>> {}, :meta<!AnyType> !ZAnyMemType_AnyType, :param_list<!ZAnyMemType_AnyType> [!ZMemType, !ZBool], :!Bool {:scalar<bool> false}, :!lit.struct<#TypeList <:meta<!AnyType> !ZAnyMemType_AnyType, :param_list<!ZAnyMemType_AnyType> [!ZMemType, !ZBool]>> {}>>, imm *[0,0]> imm_mem|pack_vararg) -> !kgen.none>
    enqueue[device_func](a, b)


# CHECK-LABEL:   lit.fn @"{{def[^"]*\|def[^"]*\|[^"]*}}"
# These check that it:
#  * Is taking in two origins; one for the VariadicPack itself, and a common origin for its elements
#  * It takes in a VariadicPack that references those origins correctly
#  * It is a pack vararg with the target type's element convention
# CHECK-SAME: [imm *"0_unnamed`"]
# CHECK-SAME: (%0[*""]: !lit.ref<!lit.struct<#VariadicPack <:!Bool {:scalar<bool> true}, :origin<true> _0, :!lit.struct<#Origin <:!Bool {:scalar<bool> true}, :origin<true> _0>> _1, :meta<!AnyType> !ZAnyMemType_AnyType, :param_list<!ZAnyMemType_AnyType> [!ZMemType, !ZBool], :!Bool {:scalar<bool> false}, :!lit.struct<#TypeList <:meta<!AnyType> !ZAnyMemType_AnyType, :param_list<!ZAnyMemType_AnyType> [!ZMemType, !ZBool]>> {}>>, imm *"0_unnamed`"> mut|pack_vararg)

# // -----

# Tests that prepending clarifying parameters (TAPCPTTT) works correctly in the
# presence of existing parameters.
# Raw MLIR origin must be used for this test to test correctness, as the raw
# MLIR origin type has a strong requirement for the type of the attribute `mut`,
# whereas the Origin wrapper type does not.


comptime raw_origin[mut: __mlir_type.`!kgen.scalar<bool>`] = __mlir_type[`!lit.origin<`, mut, `>`]


trait Trait1:
    comptime RetType: AnyType

    def method1[
        mut: __mlir_type.`!kgen.scalar<bool>`, //, O: raw_origin[mut]
    ](ref[O] self) -> Self.RetType:
        ...


struct Struct1[x: Int](Trait1, TrivialRegisterPassable):
    comptime RetType = Int

    def method1[
        mut: __mlir_type.`!kgen.scalar<bool>`, //, O: raw_origin[mut]
    ](ref[O] self) -> Self.RetType:
        pass

trait MyIndexable:
    def __getitem__(ref self, idx: Int) -> ref[origin_of(self).subtree] Int:
        ...

struct MyList(MyIndexable):
    var elements: List[Int]

    # More concrete origin so concrete clients get a tighter origin bound.
    def __getitem__(ref self, idx: Int) -> ref[self.elements[idx]] Int:
        return self.elements[idx]

# Check that the conversion thunk happens in terms of lit.ref.upcast
# CHECK-LABEL: lit.fn @"def[{{.*}}](ref[$1] self: {{.*}}MyList, idx: ::SIMD[{{.*}}]) thin -> ref
# CHECK-NEXT: %2 = lit.call tail[!lit.generator<defines_interior_origins
# CHECK-NEXT: %3 = lit.ref.upcast %2
# CHECK-NEXT: lit.return %3

# // -----

# The origin here is an *implicit* one (`x` is passed by value, so it has no
# origin parameter), which the thunk has to substitute in its ref result type
# just like it does in its argument types -- otherwise the result keeps talking
# about `*[0,0]` while the body talks about `0_unnamed`, and the upcast into the
# erased subtree origin is unprovable.
def get_ref(x: String) -> ref[x] String:
    return x

def form_thunk():
    var fp: def(x: String) thin -> ref[origin_of(x).subtree] String = get_ref

# CHECK-LABEL: lit.fn @"def(x: ::String) thin -> ref[*[0,0].subtree] ::String|
# CHECK-SAME: refresult -> !lit.ref<!String, imm #lit.origin.subtree<#kgen.param.decl.ref<"0_unnamed`">
# CHECK-NEXT: %1 = lit.call
# CHECK-NEXT: %2 = lit.ref.upcast %1 : <!String, imm *"0_unnamed`"> -> <!String, imm #lit.origin.subtree<#kgen.param.decl.ref<"0_unnamed`">
# CHECK-NEXT: lit.return %2

struct NestedAccessMemType:
    pass


def read_nested_access_mem(x: NestedAccessMemType) __accesses(
    nested_origins=.read_none,
):
    pass


def form_nested_access_thunk[mode: NestedOriginAccess]():
    # The ref convention forces a thunk, and only the target type mentions mode.
    comptime converted: def(mut NestedAccessMemType) thin __accesses(
        nested_origins=mode,
    ) = read_nested_access_mem


# CHECK-LABEL: lit.fn @"def[::NestedOriginAccess](mut function_types::NestedAccessMemType)
# CHECK-SAME: thunkKey = {{.*}}nested_origin_access({{.*}}!NestedOriginAccess *(0,0)
# CHECK: lit.call tail[{{.*}}callee][muttoimm
