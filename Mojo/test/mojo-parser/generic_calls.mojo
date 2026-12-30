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

# ===----------------------------------------------------------------------=== #
# Actual tests
# ===----------------------------------------------------------------------=== #


@fieldwise_init
struct RegPassable(ImplicitlyCopyable, RegisterPassable):
    pass


@fieldwise_init
struct MemOnly(ImplicitlyCopyable):
    pass


def owned_generic[T: AnyType](var x: T):
    pass


def borrowed_generic[T: AnyType](x: T):
    pass


# CHECK-LABEL: lit.fn @"test_owned
# CHECK-SAME: (%x: !RegPassable owned, %y: !lit.ref<!MemOnly, mut *"y`"> owned_in_mem)
def test_owned(var x: RegPassable, var y: MemOnly):
    # CHECK: [[X:%.*]] = lit.var.decl "x" arg
    # CHECK: [[XIMUT:%.*]] = lit.ref.immut [[X]]
    # CHECK: lit.call {{.*}}::@"borrowed_generic{{.*}}<{{.*}}>([[XIMUT]])
    borrowed_generic(x)

    # CHECK: [[YIMUT:%.*]] = lit.ref.immut %y
    # CHECK: lit.call {{.*}}::@"borrowed_generic{{.*}}<{{.*}}>([[YIMUT]])
    borrowed_generic(y)

    # CHECK: [[XIMM:%.*]] = lit.ref.immut [[X]]
    # CHECK: [[XCOPY:%.*]] = lit.var.decl
    # CHECK: lit.call {{.*}}::@RegPassable::@"__init__{{.*}}copy"
    # CHECK: lit.call {{.*}}::@"owned_generic{{.*}}<{{.*}}>([[XCOPY]])
    owned_generic(x)

    # CHECK: [[YCOPY:%.*]] = lit.var.decl
    # CHECK: lit.memcpy %y, [[YCOPY]]
    # CHECK: lit.call {{.*}}::@"owned_generic{{.*}}<{{.*}}>([[YCOPY]])
    owned_generic(y)

    # CHECK: lit.call {{.*}}::@"owned_generic{{.*}}<{{.*}}>([[X]])
    owned_generic(x^)

    # CHECK: lit.call {{.*}}::@"owned_generic{{.*}}<{{.*}}>(%y)
    owned_generic(y^)


# CHECK-LABEL: lit.fn @"test_borrowed{{.*}}(%x: !RegPassable, %y: !lit.ref<!MemOnly, imm {{.*}}> imm_mem)
def test_borrowed(x: RegPassable, y: MemOnly):
    # CHECK-NEXT: [[XSPILL:%.*]] = lit.var.decl
    # CHECK-NEXT: lit.ref.store %x, [[XSPILL]]
    # CHECK-NEXT: [[XBORROW:%.*]] = lit.ref.immut [[XSPILL]]
    # CHECK-NEXT: lit.call {{.*}}::@"borrowed_generic{{.*}}<{{.*}}>([[XBORROW]])
    borrowed_generic(x)

    # CHECK-NEXT: lit.call {{.*}}::@"borrowed_generic{{.*}}<{{.*}}>(%y)
    borrowed_generic(y)

    # CHECK: [[XCOPY:%.*]] = lit.var.decl "__call_result_tmp__"
    # CHECK: lit.call {{.*}}::@RegPassable::@"__init__{{.*}}copy"
    # CHECK: lit.call {{.*}}::@"owned_generic{{.*}}<{{.*}}>([[XCOPY]])
    owned_generic(x)

    # CHECK: [[YCOPY:%.*]] = lit.var.decl
    # CHECK: lit.memcpy %y, [[YCOPY]]
    # CHECK: lit.call {{.*}}::@"owned_generic{{.*}}<{{.*}}>([[YCOPY]])
    owned_generic(y)


# CHECK-LABEL: lit.fn @"function_reference
def function_reference():
    # CHECK: kgen.create_func_ptr{{.*}}@"function_reference()"
    borrowed_generic(function_reference)
