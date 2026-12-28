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

comptime AnyFnPtr = __mlir_type.`!kgen.any_fn_ptr`
comptime ArgTypes = _MLIR.KGENParamListType[AnyType]


# `__concrete_fn` binds `func` to the types in `host_arg_types`, and
# `__arg_list_types` holds the argument types of the bound function.
# CHECK-LABEL: lit.fn @"fake_enqueue_function[
# CHECK-SAME: __concrete_fn: !alias_AnyFnPtr1 = rebind(:any_fn_ptr #lit.bind_device_fn_from_host_types<#kgen.param.decl.ref<"func"> : !kgen.any_fn_ptr, #kgen.param.decl.ref<"host_arg_types.values`"> : !kgen.param_list<!AnyType>>)
# CHECK-SAME: __device_arg_type_list: !alias_ArgTypes1 = rebind(:param_list<!AnyType> #lit.fn_arg_types<#kgen.param.decl.ref<"__concrete_fn"> : !kgen.any_fn_ptr>)
def fake_enqueue_function[
    host_arg_types: TypeList[Trait=AnyType, ...],
    //,
    func: AnyFnPtr,
    *,
    __concrete_fn: AnyFnPtr = __mlir_attr[
        `#lit.bind_device_fn_from_host_types<`,
        func,
        `,`,
        host_arg_types.values,
        `> : !kgen.any_fn_ptr`,
    ],
    # TODO: the only reason we need this is that we don't have function arg type
    # reflection, so we took a short path for now since parser can easily
    # extract the arg type list from a function.
    __device_arg_type_list: ArgTypes = __mlir_attr[
        `#lit.fn_arg_types<`, __concrete_fn, `> : `, ArgTypes
    ],
](*args: *host_arg_types):
    pass
