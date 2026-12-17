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

# RUN: not %mojo-build %s -o %t 2>&1 | FileCheck %s --check-prefix=PARAM
# RUN: not %mojo-build -D kernel_case=1 %s -o %t 2>&1 | FileCheck %s --check-prefix=NONPARAM
# RUN: not %mojo-build -D kernel_case=2 %s -o %t 2>&1 | FileCheck %s --check-prefix=UNREACHABLE

# An elaboration error in an offloaded function starts at the host call sites
# that requested its compilation. Related to MOCO-5582.

from std.compile import compile_info
from std.sys import codegen_unreachable, get_defined_int


def main():
    comptime kernel_case = get_defined_int["kernel_case", 0]()
    comptime if kernel_case == 0:
        # PARAM: offload_error_launch_site.mojo:[[# @LINE + 1]]:{{[0-9]+}}: error: call expansion failed
        print(launch[2]())
    elif kernel_case == 1:
        # NONPARAM: offload_error_launch_site.mojo:[[# @LINE + 1]]:{{[0-9]+}}: error: call expansion failed
        print(compile_info[bad_kernel]().asm.byte_length())
    else:
        # UNREACHABLE: offload_error_launch_site.mojo:[[# @LINE + 1]]:{{[0-9]+}}: error: call expansion failed
        print(compile_info[host_only_kernel]().asm.byte_length())


def launch[m: Int]() -> Int:
    # PARAM: offload_error_launch_site.mojo:[[# @LINE + 1]]:{{[0-9]+}}: note: call expansion failed
    return compile_info[kernel[m * 2]]().asm.byte_length()


# PARAM: offload_error_launch_site.mojo:[[# @LINE + 1]]:5: note: function instantiation failed
def kernel[n: Int]():
    check[n]()


# NONPARAM: offload_error_launch_site.mojo:[[# @LINE + 1]]:5: note: function instantiation failed
def bad_kernel():
    check[4]()


def host_only_kernel():
    # UNREACHABLE: offload_error_launch_site.mojo:[[# @LINE + 1]]:{{[0-9]+}}: note: call expansion failed
    codegen_unreachable[True, "host only"]()
    # UNREACHABLE: codegen unreachable: host only


def check[n: Int]():
    # PARAM: constraint failed: n must be a multiple of 8
    # NONPARAM: constraint failed: n must be a multiple of 8
    comptime assert n % 8 == 0, "n must be a multiple of 8"
