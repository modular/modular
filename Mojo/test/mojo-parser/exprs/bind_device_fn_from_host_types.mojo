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

comptime AnyFnPtr = __mlir_type.`!kgen.any_fn_ptr`


# The default of `__concrete_fn` binds `func` to the types in `host_arg_types`.
# CHECK-LABEL: lit.fn @"fake_enqueue_function[
# CHECK-SAME: func: !alias_AnyFnPtr1, *, __concrete_fn: !alias_AnyFnPtr1 = rebind(:any_fn_ptr #lit.bind_device_fn_from_host_types<#kgen.param.decl.ref<"func"> : !kgen.any_fn_ptr, #kgen.param.decl.ref<"host_arg_types.values`"> : !kgen.param_list<!AnyType>>)
def fake_enqueue_function[
    host_arg_types: TypeList[Trait=AnyType, ...],
    //,
    func: AnyFnPtr,
    *,
    __concrete_fn: AnyFnPtr = __bind_device_fn_from_host_types(
        func, host_arg_types
    ),
](*args: *host_arg_types):
    pass
