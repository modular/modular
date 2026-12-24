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

# RUN: %parse-mojo-isolated %s --kgen-print-inline-type-values -verify-diagnostics | FileCheck %s

from std.reflection import reflect

# ===----------------------------------------------------------------------=== #
# Support types
# ===----------------------------------------------------------------------=== #


trait RPTTrait(TrivialRegisterPassable):
    pass


# ===----------------------------------------------------------------------=== #
# Destructor tests
# ===----------------------------------------------------------------------=== #


# CHECK-LABEL: lit.struct.decl @DtorExample1
# Trivial destructor because it's trivial and not explicit.
# CHECK: kgen.witness "__unsafe_is_trivially_deinitable" : !Bool = {:scalar<bool> true}
struct DtorExample1(AnyType, TrivialRegisterPassable):
    var a: Int


# CHECK-LABEL: lit.struct.decl @DtorExample2
# Non-trivial destructor because it is explicit.
# CHECK: kgen.witness "__unsafe_is_trivially_deinitable" : !Bool = {:scalar<bool> false}
struct DtorExample2(AnyType, RegisterPassable):
    var a: Int

    def __deinit__(deinit self):
        pass


# CHECK-LABEL: lit.struct.decl @DtorExample3
# The destructor flag follows the field's witness even under an RPTrivial bound.
# CHECK: kgen.witness "__unsafe_is_trivially_deinitable" : !Bool = #kgen.get_witness<:{{.*}} T, @{{.*}}::@Deinitable, "__unsafe_is_trivially_deinitable">
struct DtorExample3[T: RPTTrait](Movable where False):
    var thing: Self.T


# CHECK-LABEL: lit.struct.decl @DtorExample4
# Dtor is trivial if T's dtor is trivial.
# CHECK: lit.alias.decl __unsafe_is_trivially_deinitable:
# CHECK-SAME: <#kgen.get_witness<:!AnyType_Deinitable T, {{.*}}"__unsafe_is_trivially_deinitable">>
# expected-warning @below {{redundant trait composition: 'Deinitable' already implies 'AnyType}}
struct DtorExample4[T: AnyType & Deinitable](Movable where False):
    var thing: Self.T


# ===----------------------------------------------------------------------=== #
# Copy/Move synthesis tests
# ===----------------------------------------------------------------------=== #


struct IntPair(ImplicitlyCopyable):
    var x: Int
    var y: Int


struct IntPairWrapper(ImplicitlyCopyable):
    var value: IntPair


# CHECK-LABEL: lit.struct.decl @IntPairWrapper
# CHECK-LABEL: lit.fn @"copy
# CHECK-SAME: (%self: !lit.ref<!IntPairWrapper{{.*}}> imm_mem,
# CHECK-SAME: %__result__: !lit.ref<!IntPairWrapper{{.*}}> byref_result)
# CHECK-NEXT: lit.call {{.*}}@Copyable::@"copy($0){{.*}}(%self, %__result__)


# CHECK-LABEL: lit.fn @"testCopyMoveSynth
def testCopyMoveSynth(var a: IntPair, var b: IntPairWrapper):
    # CHECK: lit.memcpy %a, %aCopy
    var aCopy = a

    # CHECK: lit.call {{.*}}IntPair::@"__init__{{.*}}"{{.*}}({{.*}}, %aMove){{.*}}*, "move"
    var aMove = a^

    # CHECK: lit.call {{.*}}IntPair::@"copy{{.*}}({{.*}}, %aExCopy)
    var aExCopy = a.copy()

    # CHECK: lit.memcpy %b, %bCopy
    var bCopy = b

    # CHECK: lit.call {{.*}}IntPairWrapper::@"__init__{{.*}}"{{.*}}({{.*}}, %bMove){{.*}}*, "move"
    var bMove = b^

    # CHECK: lit.call {{.*}}IntPairWrapper::@"copy{{.*}}({{.*}}, %bExCopy)
    var bExCopy = b.copy()


struct IntPairNT(ImplicitlyCopyable):
    var x: Int
    var y: Int
    comptime __unsafe_is_trivially_copyable = False


struct IntPairWrapperNT(ImplicitlyCopyable):
    var value: IntPairNT


# CHECK-LABEL: lit.fn @"testCopyMoveSynthNonTrivial
def testCopyMoveSynthNonTrivial(var a: IntPairNT, var b: IntPairWrapperNT):
    # CHECK: lit.call {{.*}}IntPairNT::@"__init__{{.*}}"{{.*}}({{.*}}, %aCopy){{.*}}*, "copy"
    var aCopy = a

    # CHECK: lit.call {{.*}}IntPairNT::@"__init__{{.*}}"{{.*}}({{.*}}, %aMove){{.*}}*, "move"
    var aMove = a^

    # CHECK: lit.call {{.*}}IntPairNT::@"copy{{.*}}({{.*}}, %aExCopy)
    var aExCopy = a.copy()

    # CHECK: lit.call {{.*}}IntPairWrapperNT::@"__init__{{.*}}"{{.*}}({{.*}}, %bCopy){{.*}}*, "copy"
    var bCopy = b

    # CHECK: lit.call {{.*}}IntPairWrapperNT::@"__init__{{.*}}"{{.*}}({{.*}}, %bMove){{.*}}*, "move"
    var bMove = b^

    # CHECK: lit.call {{.*}}IntPairWrapperNT::@"copy{{.*}}({{.*}}, %bExCopy)
    var bExCopy = b.copy()


# ===----------------------------------------------------------------------=== #
# Fieldwise init tests
# ===----------------------------------------------------------------------=== #


@fieldwise_init
struct FieldwiseInitExample1[T: Movable & Deinitable](Movable where False):
    var x: Int
    var y: Self.T


# CHECK-LABEL: lit.struct.decl @FieldwiseInitExample1
# CHECK: lit.fn @"__init__(::SIMD
# CHECK-SAME: (%x: !lit.ref<:meta<!Int> #alias_Int, mut *"x`"> owned_in_mem, %y: !lit.ref<:!AnyType_Deinitable_Movable T, mut *"y`"> owned_in_mem,
# CHECK-SAME: ?, %self: !lit.ref<{{.*}}> byref_result)
# CHECK-NEXT: [[TMP:%.*]] = lit.ref.struct.ger %self[x]
# CHECK-NEXT: [[X:%.*]] = lit.load.consume %x
# CHECK-NEXT: lit.ref.store [[X]], [[TMP]]
# CHECK-NEXT: [[TMP:%.*]] = lit.ref.struct.ger %self[y]
# CHECK-NEXT: lit.call{{.*}}"__init__(move:$0$)">{{.*}}(%y, [[TMP]])
# CHECK-NEXT: %none = kgen.param.constant: none = <#kgen.none>


# CHECK-LABEL: lit.struct.decl @FieldwiseInitExample2
@fieldwise_init("implicit")
struct FieldwiseInitExample2(Movable where False):
    var x: Int


# CHECK-LABEL: lit.fn @"testFieldwiseInitExample2
# CHECK: [[REBOUND:%.*]] = kgen.rebind %a
# CHECK: [[ARG:%.*]] = lit.var.decl "anonymous*" synth
# CHECK: lit.ref.store [[REBOUND]], [[ARG]]
# CHECK: FieldwiseInitExample2::@"__init__{{.*}}([[ARG]], %b)
def testFieldwiseInitExample2(a: Int):
    var b: FieldwiseInitExample2 = a


# Register passable example.
# CHECK-LABEL: lit.struct.decl @FieldwiseInitExample3
@fieldwise_init("implicit")
struct FieldwiseInitExample3(RegisterPassable):
    var x: Int


# ===----------------------------------------------------------------------=== #
# Shadow auto-parameterized parameters
# ===----------------------------------------------------------------------=== #


struct MyParam[p: Int](Movable where False):
    pass


trait TraitWithPAlias:
    comptime p: Int = 42


# CHECK-LABEL: lit.struct.decl @MyStruct
# CHECK-SAME: <[{{.*}}]*"[[P1:.*]]": !Int, [{{.*}}]*"[[P2:.*]]": !Int, +, p: !Int,
# CHECK-SAME: m1: !lit.struct<#MyParam <:!Int *"[[P1]]">>, m2: !lit.struct<#MyParam <:!Int *"[[P2]]">>
struct MyStruct[p: Int, m1: MyParam[_], m2: MyParam[_]](Movable where False):
    # CHECK: lit.fn @"__init__()"[
    def __init__(out self):
        pass


# CHECK-LABEL: lit.struct.decl @MyStructWithPVar
struct MyStructWithPVar[m1: MyParam[_]](Movable where False):
    def __init__(out self):
        pass

    # COM: Ensure there's no conflict with this var.
    var p: Int


# CHECK-LABEL: lit.struct.decl @MyStructWithPAlias
struct MyStructWithPAlias[m1: MyParam[_]](Movable where False):
    def __init__(out self):
        pass

    # COM: Ensure there's no conflict with this alias.
    comptime p: Int = 2


# CHECK-LABEL: lit.struct.decl @MyStructWithTraitWithPAlias
struct MyStructWithTraitWithPAlias[m1: MyParam[_]](TraitWithPAlias, Movable where False):
    # COM: Ensure there's no conflict with the inherited alias.
    def __init__(out self):
        pass


# CHECK-LABEL: lit.struct.decl @MyStructWithPFunc
struct MyStructWithPFunc[m1: MyParam[_]](Movable where False):
    def __init__(out self):
        pass

    # COM: Ensure there's no conflict with this method (single definition).
    def p(self, x: Int):
        pass


# CHECK-LABEL: lit.struct.decl @MyStructWith2PFuncs
struct MyStructWith2PFuncs[m1: MyParam[_]](Movable where False):
    def __init__(out self):
        pass

    # COM: Ensure there's no conflict with this method (multiple definitions).
    def p(self):
        pass

    def p(self, x: Int):
        pass


# ===----------------------------------------------------------------------=== #
# Nonmaterializable
# ===----------------------------------------------------------------------=== #


@fieldwise_init("implicit")
struct NmTarget(TrivialRegisterPassable):
    var x: Bool

    @always_inline("builtin")
    @implicit
    def __init__(out self, nms: NmStruct):
        self.x = True if (nms.x == 77) else False

    def __bool__(self) -> Bool:
        return self.x


@__nonmaterializable(NmTarget)
struct NmStruct(TrivialRegisterPassable):
    var x: Int

    @always_inline("builtin")
    @implicit
    def __init__(out self, x: Int):
        self.x = x

    @always_inline("builtin")
    def __add__(self, rhs: Self) -> Self:
        return NmStruct(self.x + rhs.x)


# CHECK: lit.alias.decl{{.*}}notMaterializedAlias{{.*}}NmStruct{{.*}}77
comptime notMaterializedAlias = NmStruct(77)
# CHECK: lit.alias.decl{{.*}}notMaterializedButConverted{{.*}}: !NmTarget = {{.*}}{:scalar<bool> false}})>
comptime notMaterializedButConverted: NmTarget = NmStruct(76)


def tail_types[T: AnyType, *U: AnyType](a: T, *b: *U):
    pass


def nmTargetNoop(x: NmTarget):
    pass


def explicit_non_nm_target[T: NmStruct]():
    pass


def nmResult() -> NmStruct:
    pass


# CHECK-LABEL: lit.fn @"useNonmaterializable
def useNonmaterializable(p: Bool):
    # CHECK: lit.var.decl "gotConverted1" var : !lit.ref<!NmTarget
    # CHECK: kgen.param.constant: !NmTarget {{.*}}{:scalar<bool> true}
    var gotConverted1 = NmStruct(76) + NmStruct(1)
    # CHECK: lit.var.decl "gotConverted2" var : !lit.ref<!NmTarget
    # CHECK: kgen.param.constant: !NmTarget {{.*}}{:scalar<bool> false}
    var gotConverted2 = notMaterializedAlias + NmStruct(1)
    # CHECK: lit.alias.decl{{.*}}useIfAlias{{.*}}NmStruct{{.*}}2
    comptime useIfAlias = NmStruct(2) if True else NmStruct(3)
    # CHECK: lit.var.decl "useIfVar" var : !lit.ref<!NmTarget
    var useIfVar = NmStruct(2) if p else NmStruct(77)

    # CHECK: lit.var.decl "useIfVarLopsided" var : !lit.ref<!NmTarget
    var useIfVarLopsided = NmTarget(False) if not p else NmStruct(77)

    # CHECK: lit.var.decl "useOrVar1" var : !lit.ref<!NmTarget
    var useOrVar1 = NmStruct(2) or NmStruct(77)
    # CHECK: lit.var.decl "useOrVar2" var : !lit.ref<!NmTarget
    var useOrVar2 = NmStruct(2) or NmStruct(3)
    # CHECK: lit.var.decl "useAndVar1" var : !lit.ref<!NmTarget
    var useAndVar1 = NmStruct(2) and NmStruct(77)
    # CHECK: lit.var.decl "useAndVar2" var : !lit.ref<!NmTarget
    var useAndVar2 = NmStruct(77) and NmStruct(77)

    # Test that parameter inference using nonmaterializable gives the target,
    # not the nonmaterializable type.
    # CHECK: lit.call {{.*}}tail_types{{.*}}<:param_list<!AnyType> [], :!AnyType !NmTarget,
    tail_types(NmStruct(5))
    # CHECK: lit.call {{.*}}tail_types{{.*}}<:param_list<!AnyType> [!NmTarget], :!AnyType !NmTarget,
    tail_types(NmStruct(5), NmStruct(6))

    # However, if the type is the explicitly not the nm-target, it should also work
    # CHECK: call {{.*}}explicit_non_nm_target{{.*}}<:!NmStruct {{.*}}>
    explicit_non_nm_target[NmStruct(5)]()

    # CHECK-NEXT: [[TMP:%.*]] = lit.call {{.*}}nmResult{{.*}}()
    # CHECK: %nmResult = lit.var.decl
    # CHECK-NEXT: [[TMP2:%.*]] = lit.call {{.*}}NmTarget::@"__init__{{.*}}([[TMP]])
    # CHECK-NEXT: lit.ref.store [[TMP2]], %nmResult
    var nmResult = nmResult()


# Looking up InputType requires resolving Box's body. Copy and move synthesis
# must not resolve the ordinary initializer, which depends on InputType.
comptime InputType = Box.Element


struct Box(Copyable, Movable):
    comptime Element = Int
    var value: Int

    def __init__(out self, value: InputType):
        self.value = value

    def __init__(out self, *, `copy`: Self):
        self.value = `copy`.value + 1


# CHECK: kgen.witness "__init__(copy:$0)" {{.*}}@Box::@"__init__(copy:
# CHECK-LABEL: lit.fn @"make_box(
# CHECK: lit.call {{.*}}__init__{{.*}}value
# CHECK: lit.call {{.*}}@"copy(
def make_box() -> Box:
    return Box(7).copy()


# CHECK-LABEL: lit.struct.decl @FieldDefaults
# CHECK: lit.struct.field literal : [[INT:![^ ]+]] =
# CHECK: lit.struct.field from_param : !Int =
# CHECK: lit.struct.field required : [[INT]]{{$}}
struct FieldDefaults[n: Int]:
    var literal: Int = 3
    var from_param = Self.n + 1
    var required: Int

    # CHECK-LABEL: lit.fn @"__init__
    # CHECK-SAME: (%value: !Int
    # CHECK: [[LITERAL:%.*]] = lit.ref.struct.ger %self[literal]
    # CHECK-NEXT: lit.materialize_into [[LITERAL]]
    # CHECK-NEXT: [[PARAM:%.*]] = lit.ref.struct.ger %self[from_param]
    # CHECK-NEXT: lit.materialize_into [[PARAM]]
    # CHECK: lit.ref.struct.ger %self[required]
    def __init__(out self, value: Int):
        self.required = value
        self.literal = value

    # CHECK-LABEL: lit.fn @"__init__
    # CHECK-SAME: (%value: !Bool
    # CHECK: [[LITERAL:%.*]] = lit.ref.struct.ger %self[literal]
    # CHECK-NEXT: lit.materialize_into [[LITERAL]]
    # CHECK-NEXT: [[PARAM:%.*]] = lit.ref.struct.ger %self[from_param]
    # CHECK-NEXT: lit.materialize_into [[PARAM]]
    # CHECK: lit.ref.struct.ger %self[required]
    def __init__(out self, value: Bool):
        self.required = self.from_param


# CHECK-LABEL: lit.struct.decl @TransferFieldDefault
struct TransferFieldDefault(Copyable, Movable):
    var value = 42

    # CHECK-LABEL: lit.fn @"__init__(copy:
    # CHECK-NOT: lit.materialize_into
    # CHECK: lit.return
    def __init__(out self, *, copy: Self):
        self.value = copy.value

    # CHECK-LABEL: lit.fn @"__init__(move:
    # CHECK-NOT: lit.materialize_into
    # CHECK: lit.return
    def __init__(out self, *, deinit move: Self):
        self.value = move.value


# CHECK-LABEL: lit.struct.decl @RegisterFieldDefault
# CHECK: lit.struct.field value : [[INT]] = {{.*}} = 42}> : !Int> : [[INT]]
struct RegisterFieldDefault(TrivialRegisterPassable):
    var value = 42

    # CHECK: [[SELF:%.*]] = lit.var.decl "self" initoutarg
    # CHECK: [[FIELD:%.*]] = lit.ref.struct.ger [[SELF]][value]
    # CHECK-NEXT: lit.materialize_into [[FIELD]]
    def __init__(out self):
        pass


@fieldwise_init
struct ReflectedPinned(not Movable):
    var value: Int


struct ReflectedDefaults[n: Int](not Movable):
    var required: Int
    var typed: Int = Self.n + 1
    var inferred = 7
    var empty: Optional[Int] = None
    var pinned = ReflectedPinned(5)


# CHECK-LABEL: lit.fn @"check_reflected_defaults(
# CHECK-NOT: param.assert
# CHECK: lit.return
def check_reflected_defaults():
    comptime r = reflect[ReflectedDefaults[40]]
    comptime assert not r._has_field_default[0]
    comptime assert r._has_field_default[1]
    comptime assert r._field_default_value[1] == 41
    comptime assert r._field_default_value[2] == 7
    comptime assert r._has_field_default[3]  # An explicit None is a default.
    comptime assert r._has_field_default[4]

    # The accessor must type-check without fetching a missing default or
    # requiring that the reflected field be movable.
    comptime missing = r.field_default[0]
    comptime pinned = r.field_default[4]
    comptime assert type_of(missing) == Optional[Int]
    comptime assert type_of(pinned) == Optional[ReflectedPinned]
