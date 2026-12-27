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

# RUN: %parse-mojo-isolated %s --kgen-print-inline-type-values | FileCheck %s


struct X_T(ImplicitlyCopyable):
    pass


struct Y_T(ImplicitlyCopyable):
    pass


struct X_N(ImplicitlyCopyable):
    def __deinit__(deinit self):
        pass


struct X_T_U(ImplicitlyCopyable):
    def __deinit__(deinit self):
        pass

    # User marked __del__as trivial
    comptime __unsafe_is_trivially_deinitable: Bool = True


# CHECK-LABEL: lit.struct.decl @C
#  CHECK-SAME: <X: [[X_TYPE:!.*]], Y: [[Y_TYPE:!.*]]>
struct C[
    X: ImplicitlyCopyable & Deinitable, Y: ImplicitlyCopyable & Deinitable
](ImplicitlyCopyable):
    var x: Self.X
    var y: Self.Y

    # CHECK-LABEL:  kgen.conformance @{{.*}}::@AnyType {
    # CHECK-NEXT:   }

    # CHECK-LABEL:  kgen.conformance @{{.*}}::@Copyable {
    # CHECK-NEXT:      kgen.witness "__init__{{.*}}(*, "copy":{{.*}}"
    # CHECK-NEXT:      kgen.witness "copy{{.*}}"
    # CHECK: kgen.witness "__unsafe_is_trivially_copyable" : !Bool = {_mlir_value: scalar<bool> = and({{.*}})}

    # CHECK-LABEL:  kgen.conformance @{{.*}}::@Deinitable {
    # CHECK-NEXT:    kgen.witness "__deinit__{{.*}}"
    # CHECK: kgen.witness "__unsafe_is_trivially_deinitable" : !Bool = {_mlir_value: scalar<bool> = and({{.*}})}

    # CHECK-LABEL:  kgen.conformance @{{.*}}::@ImplicitlyCopyable {
    # CHECK-NEXT:   }

    # CHECK-LABEL:  kgen.conformance @{{.*}}::@Movable {
    # CHECK-NEXT:    kgen.witness "__init__{{.*}}(*, "move":{{.*}}"
    # CHECK: kgen.witness "__unsafe_is_trivially_movable" : !Bool = {_mlir_value: scalar<bool> = and({{.*}})}


# CHECK-LABEL: lit.struct.decl @StructMLIRTypeOnly
struct StructMLIRTypeOnly(ImplicitlyCopyable):
    var x: __mlir_type.index
    var y: __mlir_type.index

    # CHECK-DAG: lit.alias.decl __unsafe_is_trivially_deinitable: !Bool = <{:scalar<bool> true}>
    # CHECK-DAG: lit.alias.decl __unsafe_is_trivially_movable: !Bool = <{:scalar<bool> true}>
    # CHECK-DAG: lit.alias.decl __unsafe_is_trivially_copyable: !Bool = <{:scalar<bool> true}>


# MOCO-2396:
# CHECK-LABEL: lit.struct.decl @NotTrivial
struct NotTrivial(Copyable):
    def __init__(out self, *, copy: Self):
        pass

    def __init__(out self, *, deinit move: Self):
        pass

    def __deinit__(deinit self):
        pass

    # CHECK-DAG: lit.alias.decl __unsafe_is_trivially_deinitable: !Bool = <{:scalar<bool> false}>
    # CHECK-DAG: lit.alias.decl __unsafe_is_trivially_movable: !Bool = <{:scalar<bool> false}>
    # CHECK-DAG: lit.alias.decl __unsafe_is_trivially_copyable: !Bool = <{:scalar<bool> false}>


# CHECK-LABEL: lit.struct.decl @Wrapper
struct Wrapper(Copyable):
    var value: NotTrivial

    # Should be parser-folded.

    # CHECK-DAG: lit.alias.decl __unsafe_is_trivially_deinitable: !Bool = <{:scalar<bool> false}>
    # CHECK-DAG: lit.alias.decl __unsafe_is_trivially_movable: !Bool = <{:scalar<bool> false}>
    # CHECK-DAG: lit.alias.decl __unsafe_is_trivially_copyable: !Bool = <{:scalar<bool> false}>


# CHECK-LABEL: lit.struct.decl @TrivialFieldGen
# CHECK: lit.alias.decl __unsafe_is_trivially_deinitable: !Bool = <#kgen.get_witness<:!AnyType_Deinitable_Movable T, @{{.*}}::@Deinitable, "__unsafe_is_trivially_deinitable">>
# CHECK: lit.alias.decl __unsafe_is_trivially_movable: !Bool = <#kgen.get_witness<:!AnyType_Deinitable_Movable T, @{{.*}}::@Movable, "__unsafe_is_trivially_movable">>
struct TrivialFieldGen[T: Movable & Deinitable](Movable):
    var z: Self.T
    var y: Int
    var q: Self.T


# CHECK-LABEL: lit.struct.decl @TestTrivialRegisterPassable
# CHECK: lit.alias.decl __unsafe_is_trivially_deinitable: !Bool = <#kgen.get_witness<:{{.*}} T, @{{.*}}::@Deinitable, "__unsafe_is_trivially_deinitable">>
# CHECK: lit.alias.decl __unsafe_is_trivially_movable: !Bool = <#kgen.get_witness<:{{.*}} T, @{{.*}}::@Movable, "__unsafe_is_trivially_movable">>
# CHECK: lit.alias.decl __unsafe_is_trivially_copyable: !Bool = <#kgen.get_witness<:{{.*}} T, @{{.*}}::@Copyable, "__unsafe_is_trivially_copyable">>
struct TestTrivialRegisterPassable[T: TrivialRegisterPassable](Copyable):
    var _value: Self.T


struct RegisterField[trivial: Bool](TrivialRegisterPassable):
    comptime __unsafe_is_trivially_deinitable = Self.trivial
    comptime __unsafe_is_trivially_copyable = Self.trivial
    var value: Int


# CHECK-LABEL: lit.struct.decl @RegisterFieldWrapper
struct RegisterFieldWrapper(ImplicitlyCopyable):
    var value: RegisterField[False]

    # CHECK-DAG: lit.alias.decl __unsafe_is_trivially_deinitable: !Bool = <{:scalar<bool> false}>
    # CHECK-DAG: lit.alias.decl __unsafe_is_trivially_movable: !Bool = <{:scalar<bool> true}>
    # CHECK-DAG: lit.alias.decl __unsafe_is_trivially_copyable: !Bool = <{:scalar<bool> false}>


struct RegisterFieldByWitness[trivial: Bool](ImplicitlyCopyable, RegisterPassable):
    comptime __unsafe_is_trivially_deinitable = Self.trivial
    var value: Int


# CHECK-LABEL: lit.struct.decl @FieldwiseByWitness
# CHECK: lit.fn @"__init__(trivial_syn::RegisterFieldByWitness[True]$,trivial_syn::RegisterFieldByWitness[False]$)"
# CHECK-SAME: (%plain: !lit.ref<!lit.struct<#RegisterFieldByWitness <:!Bool {:scalar<bool> true}>>, mut *"plain`"> owned_in_mem,
# CHECK-SAME: %owned: !lit.ref<!lit.struct<#RegisterFieldByWitness <:!Bool {:scalar<bool> false}>>, mut *"owned`"> owned_in_mem,
@fieldwise_init
struct FieldwiseByWitness:
    var plain: RegisterFieldByWitness[True]
    var owned: RegisterFieldByWitness[False]


# MOCO-3862: overriding a base trait's defaulted `__init__` while conforming to
# a builtin `Copyable`/`Movable`/`Deinitable` trait must not crash
# trivial-special-function synthesis.
trait DefaultsInit:
    def __init__(out self, x: Int):
        _ = x


# CHECK-LABEL: lit.struct.decl @OverridesDefaultInit
struct OverridesDefaultInit(Copyable, DefaultsInit):
    def __init__(out self, x: Int):
        pass


# CHECK-LABEL: lit.struct.decl @P
struct P[T: Copyable & Deinitable](Copyable):
    # The repeated `T` field and the trivial `Int` field fold away
    # CHECK: lit.alias.decl __unsafe_is_trivially_copyable: !Bool = <#kgen.get_witness<:[[T_TYPE:!.*]] T, @{{.*}}::@Copyable, "__unsafe_is_trivially_copyable">>
    var a: Self.T
    var b: Self.T
    # follows by a trivial field
    var c: Int


# CHECK-LABEL: lit.struct.decl @TrivialView
# CHECK: lit.fn @"__deinit__{{[^"]*}}"no_nested_origin_access
# CHECK-DAG: lit.fn @"__init__(move:trivial_syn::TrivialView{{.*}}no_nested_origin_access
# CHECK-DAG: lit.fn @"__init__(copy:trivial_syn::TrivialView{{.*}}no_nested_origin_access
struct TrivialView[origin: MutOrigin](TrivialRegisterPassable):
    var ptr: Pointer[Int, Self.origin]


# CHECK-LABEL: lit.struct.decl @NontrivialView
# CHECK: lit.fn @"__deinit__{{[^"]*}}"[
# CHECK: lit.fn @"__init__(move:trivial_syn::NontrivialView
# CHECK-NOT: no_nested_origin_access
# CHECK-SAME: attributes
# CHECK: lit.fn @"__init__(copy:trivial_syn::NontrivialView
# CHECK-NOT: no_nested_origin_access
# CHECK-SAME: attributes
struct NontrivialView[origin: MutOrigin](Copyable):
    var ptr: Pointer[Int, Self.origin]
    var value: NotTrivial


# CHECK-LABEL: lit.struct.decl @RegisterView
# CHECK: lit.fn @"__init__(move:trivial_syn::RegisterView{{.*}}no_nested_origin_access
# CHECK-NEXT: %{{.*}} = lit.load.consume %move
# CHECK: lit.alias.decl __unsafe_is_trivially_movable: !Bool = <{:scalar<bool> true}>
struct RegisterView[origin: MutOrigin](Copyable, RegisterPassable):
    var ptr: Pointer[Int, Self.origin]

    def __init__(out self, *, copy: Self):
        self.ptr = copy.ptr
        self.ptr[] = 0


# CHECK-LABEL: lit.struct.decl @MemoryView
# CHECK: lit.fn @"__deinit__{{[^"]*}}"no_nested_origin_access
# CHECK: lit.fn @"__init__(move:trivial_syn::MemoryView{{.*}}no_nested_origin_access
# CHECK: lit.fn @"__init__(copy:trivial_syn::MemoryView{{.*}}no_nested_origin_access
struct MemoryView[origin: MutOrigin](Copyable):
    var ptr: Pointer[Int, Self.origin]


struct CheckedField(Copyable):
    var value: Int

    def __init__(out self, *, copy: Self) __accesses(nested_origins=.read_only):
        self.value = copy.value + 1

    def __init__(out self, *, deinit move: Self) __accesses(
        nested_origins=.read_none
    ):
        self.value = move.value + 1

    def __deinit__(deinit self) __accesses(nested_origins=.read_none):
        pass


# CHECK-LABEL: lit.struct.decl @CheckedWrapper
# CHECK: lit.fn @"__deinit__{{[^"]*}}"no_nested_origin_access
# CHECK: lit.fn @"__init__(move:trivial_syn::CheckedWrapper{{.*}}no_nested_origin_access
# CHECK: lit.call {{.*}}@CheckedField::@"__init__(move:
# CHECK: lit.fn @"__init__(copy:trivial_syn::CheckedWrapper{{.*}}no_nested_origin_exclusivity
# CHECK: lit.call {{.*}}@CheckedField::@"__init__(copy:
struct CheckedWrapper(Copyable):
    var field: CheckedField


struct UncheckedField(Copyable):
    var value: Int

    @__unsafe_nested_origins_read_only
    def __init__(out self, *, copy: Self):
        self.value = copy.value + 1

    @__unsafe_nested_origins_read_none
    def __deinit__(deinit self):
        pass


# Synthesized members use checked modes even when the field promises them
# through an unchecked decorator.
# CHECK-LABEL: lit.struct.decl @UncheckedWrapper
# CHECK: lit.fn @"__deinit__{{[^"]*}}"no_nested_origin_access
# CHECK: lit.fn @"__init__(copy:trivial_syn::UncheckedWrapper{{.*}}no_nested_origin_exclusivity
struct UncheckedWrapper(Copyable):
    var field: UncheckedField
