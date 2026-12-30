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
# Tests "Call a library at compile time" in interop/libraries.mdx: build the
# page's example with --interpreter-libs, delete the library, and run the
# program from another directory. The result is a constant, so the program
# runs without the library. A missing library fails the build.
#
# RUN: rm -rf %t.dir && mkdir -p %t.dir
# RUN: %if system-darwin %{ cp %S/libsequences_v1.dylib %t.dir/libseq.lib %} %else %{ cp %S/libsequences_v1.so %t.dir/libseq.lib %}
# RUN: %mojo-build --interpreter-libs %t.dir/libseq.lib %s -o %t.dir/main
# RUN: rm %t.dir/libseq.lib
# RUN: cd / && %t.dir/main | FileCheck %s
# RUN: not %mojo-build --interpreter-libs %t.dir/libnope_v1.lib %s -o %t.dir/nolib 2>&1 \
# RUN:   | FileCheck %s --check-prefix=NOLIB

# CHECK: 12586269025
# NOLIB: cannot read interpreter library

from std.ffi import external_call


def main():
    comptime fib_50 = external_call["fib", Int64](Int64(50))
    print(fib_50)  # 12586269025
