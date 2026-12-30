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

# Merging a sugared alias value with a deferred DLValue (e.g. a subscript with
# both `__getitem__` and `__setitem__`, or a stored field projected from one)
# across `hlcf.if` / `hlcf.comptime.if` must rebind the loaded value so both
# yields match the result type's exact MLIR sugar.


@fieldwise_init
struct FP[S: Bool](TrivialRegisterPassable):
    var raw: Int

    def __bool__(self) -> Bool:
        return self.raw != 0


comptime Q[I: Int] = FP[True]
comptime Q0 = FP[True]


@fieldwise_init
struct VecLike[T: TrivialRegisterPassable](TrivialRegisterPassable):
    var v: Self.T

    def __getitem__(self, idx: Int) -> Self.T:
        return self.v

    def __setitem__(mut self, idx: Int, val: Self.T):
        self.v = val


@fieldwise_init
struct RefVecLike[T: TrivialRegisterPassable](Copyable):
    var v: Self.T

    def __getitem__(ref self, idx: Int) -> ref[self.v] Self.T:
        return self.v

    def __setitem__(mut self, idx: Int, val: Self.T):
        self.v = val


@fieldwise_init
struct Outer[T: TrivialRegisterPassable](TrivialRegisterPassable):
    var inner: Self.T


@fieldwise_init
struct OuterVecLike[T: TrivialRegisterPassable](TrivialRegisterPassable):
    var v: Outer[Self.T]

    def __getitem__(self, idx: Int) -> Outer[Self.T]:
        return self.v

    def __setitem__(mut self, idx: Int, val: Outer[Self.T]):
        self.v = val


struct SugarArgMap(TrivialRegisterPassable):
    def __init__(out self):
        pass

    def __getitem__(self, x: Q[18]) -> FP[True]:
        return FP[True](x.raw)

    def __setitem__(mut self, x: Q[18], val: FP[True]):
        pass


# CHECK-LABEL: lit.fn @"ternary_subscript
# CHECK: hlcf.if {{.*}} -> !kgen.param<{{.*}}sugar_preserved(
# CHECK: hlcf.yield %a : !kgen.param<{{.*}}sugar_preserved(
# CHECK: } else {
# CHECK: kgen.rebind {{.*}} : !lit.struct<#FP {{.*}}> to !kgen.param<{{.*}}sugar_preserved(
# CHECK: hlcf.yield {{.*}} : !kgen.param<{{.*}}sugar_preserved(
def ternary_subscript(q: Bool, a: Q[18], b: VecLike[Q[18]]) -> Q[18]:
    return a if q else b[0]


# CHECK-LABEL: lit.fn @"ternary_subscript_lhs
# CHECK: hlcf.if {{.*}} -> !lit.struct<#FP <
# CHECK: hlcf.yield %{{.*}} : !lit.struct<#FP <
# CHECK: } else {
# CHECK: hlcf.yield %{{.*}} : !lit.struct<#FP <
def ternary_subscript_lhs(q: Bool, a: Q[18], b: VecLike[Q[18]]) -> Q[18]:
    return b[0] if q else a


# CHECK-LABEL: lit.fn @"ternary_subscript_comptime
# CHECK: hlcf.comptime.if {{.*}} -> !kgen.param<{{.*}}sugar_preserved(
# CHECK: hlcf.comptime.yield %a : !kgen.param<{{.*}}sugar_preserved(
# CHECK: } else {
# CHECK: hlcf.comptime.yield {{.*}} : !kgen.param<{{.*}}sugar_preserved(
def ternary_subscript_comptime[
    c: Bool
](a: Q[18], b: VecLike[Q[18]]) -> Q[18]:
    return a if c else b[0]


# CHECK-LABEL: lit.fn @"ternary_ref_getter
# CHECK: hlcf.if {{.*}} -> !kgen.param<{{.*}}sugar_preserved(
# CHECK: hlcf.yield %a : !kgen.param<{{.*}}sugar_preserved(
# CHECK: } else {
# CHECK: hlcf.yield {{.*}} : !kgen.param<{{.*}}sugar_preserved(
def ternary_ref_getter(q: Bool, a: Q[18], b: RefVecLike[Q[18]]) -> Q[18]:
    return a if q else b[0]


# CHECK-LABEL: lit.fn @"ternary_stored_attr
# CHECK: hlcf.if {{.*}} -> !kgen.param<{{.*}}sugar_preserved(
# CHECK: hlcf.yield %a : !kgen.param<{{.*}}sugar_preserved(
# CHECK: } else {
# CHECK: hlcf.yield {{.*}} : !kgen.param<{{.*}}sugar_preserved(
def ternary_stored_attr(q: Bool, a: Q[18], b: OuterVecLike[Q[18]]) -> Q[18]:
    return a if q else b[0].inner


# CHECK-LABEL: lit.fn @"ternary_nonparametric_alias
# CHECK: hlcf.if {{.*}} -> !alias_Q0
# CHECK: hlcf.yield %a : !alias_Q0
# CHECK: } else {
# CHECK: kgen.rebind {{.*}} : !lit.struct<#FP {{.*}}> to !alias_Q0
# CHECK: hlcf.yield {{.*}} : !alias_Q0
def ternary_nonparametric_alias(q: Bool, a: Q0, b: VecLike[Q0]) -> Q0:
    return a if q else b[0]


# CHECK-LABEL: lit.fn @"bool_and_subscript
# CHECK: hlcf.if {{.*}} -> !kgen.param<{{.*}}sugar_preserved(
# CHECK: hlcf.yield {{.*}} : !kgen.param<{{.*}}sugar_preserved(
# CHECK: } else {
# CHECK: hlcf.yield %a : !kgen.param<{{.*}}sugar_preserved(
def bool_and_subscript(a: Q[18], b: VecLike[Q[18]]) -> Q[18]:
    return a and b[0]


# CHECK-LABEL: lit.fn @"bool_or_subscript
# CHECK: hlcf.if {{.*}} -> !kgen.param<{{.*}}sugar_preserved(
# CHECK: hlcf.yield %a : !kgen.param<{{.*}}sugar_preserved(
# CHECK: } else {
# CHECK: hlcf.yield {{.*}} : !kgen.param<{{.*}}sugar_preserved(
def bool_or_subscript(a: Q[18], b: VecLike[Q[18]]) -> Q[18]:
    return a or b[0]


# CHECK-LABEL: lit.fn @"ternary_sugar_from_subscript_arg
# CHECK: hlcf.if {{.*}} -> !lit.struct<#FP <
# CHECK: hlcf.yield %{{.*}} : !lit.struct<#FP <
# CHECK: } else {
# CHECK: hlcf.yield %a : !lit.struct<#FP <
def ternary_sugar_from_subscript_arg(
    q: Bool, a: FP[True], s: SugarArgMap, idx: Q[18]
) -> FP[True]:
    return s[idx] if q else a


# CHECK-LABEL: lit.fn @"ternary_sugar_from_subscript_arg_rhs
# CHECK: hlcf.if {{.*}} -> !lit.struct<#FP <
# CHECK: hlcf.yield %a : !lit.struct<#FP <
# CHECK: } else {
# CHECK: hlcf.yield %{{.*}} : !lit.struct<#FP <
def ternary_sugar_from_subscript_arg_rhs(
    q: Bool, a: FP[True], s: SugarArgMap, idx: Q[18]
) -> FP[True]:
    return a if q else s[idx]


# Inferred list literals coerce `b[0]` via `rebindValue` and then load the
# `DLValue` with an untyped destination during `Array.__init__` binding.
# CHECK-LABEL: lit.fn @"list_inferred_ref_subscript
# CHECK: kgen.rebind %{{.*}} : !lit.ref<!lit.struct<#FP {{.*}}> to !lit.ref<{{.*}}sugar_preserved(
# CHECK: lit.ref.load %{{.*}} : <{{.*}}sugar_preserved(
def list_inferred_ref_subscript(a: Q[18], b: RefVecLike[Q[18]]):
    var xs = [a, b[0]]
    _ = xs^
