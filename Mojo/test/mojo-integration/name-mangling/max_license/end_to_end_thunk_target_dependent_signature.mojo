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
#
# Regression test: `get_function_name` of a function passed through a
# variadic function parameter, inside an offloaded function, when the
# function's signature depends on a comptime call on the target accelerator.
# The parameter makes the function a transparent thunk. Rebinding the
# thunk's callee is not ready until the comptime call is elaborated on the
# offload side, and the compiler crashed instead of retrying.
#
# Cross-compiled to NVPTX without requiring GPU hardware.
#
# ===----------------------------------------------------------------------=== #

# RUN: mkdir -p %t
# RUN: %mojo-build --emit asm \
# RUN:   --target-triple x86_64-unknown-linux-gnu \
# RUN:   --target-accelerator nvidia:sm_90a \
# RUN:   -o %t/out.s %s
# RUN: cat %t/*.ptx > %t/all_kernels.ptx
# RUN: FileCheck %s --check-prefix=CHECK-PTX --input-file=%t/all_kernels.ptx

from std.reflection import get_function_name
from std.sys.info import _accelerator_arch

from max.gpu.host import DeviceContext


def kernel[W: Int](x: SIMD[DType.uint8, W]):
    pass


@__name(t"wrapped_{get_function_name[user_def]()}")
def wrapper[
    ret_type: AnyType,
    declared_arg_types: TypeList[Trait=AnyType, ...],
    //,
    user_def: def(*args: *declared_arg_types) thin -> ret_type,
]():
    pass


def main() raises:
    var ctx = DeviceContext()
    comptime W = 1 << (_accelerator_arch().byte_length() & 3)
    _ = ctx.compile_function[wrapper[kernel[W]]]()


# CHECK-PTX: .visible .entry wrapped_kernel_{{[0-9a-f]+}}(
