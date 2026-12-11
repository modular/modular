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

# RUN: not %mojo %s 2>&1 | FileCheck %s

# CHECK: error: cannot implicitly convert 'Pointer[Int, origin_of(a, b)]' value to 'Pointer[Int, origin_of(b)]'


def main():
    var a = 1
    var b = 2
    var p = Pointer(to=a)
    var p_ab: Pointer[Int, origin_of(a, b)] = p  # OK: adds `b`
    var p_b: Pointer[Int, origin_of(b)] = p_ab  # Error: removes `a`
