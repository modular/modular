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
# Tests "Call a library at compile time" in interop/libraries.mdx: a
# compile-time call to a function the library doesn't define fails the
# build.
#
# RUN: rm -rf %t.dir && mkdir -p %t.dir
# RUN: %if system-darwin %{ cp %S/libsequences_v1.dylib %t.dir/libseq.lib %} %else %{ cp %S/libsequences_v1.so %t.dir/libseq.lib %}
# RUN: not %mojo-build --interpreter-libs %t.dir/libseq.lib %s -o %t.dir/main 2>&1 \
# RUN:   | FileCheck %s

# CHECK: failed to compile-time evaluate function call

from std.ffi import external_call


def main():
    comptime missing = external_call["lucas", Int64](Int64(50))
    print(missing)
