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

# `Array.ptr()` points at the first element, so it is rejected unless the
# length is known to be positive.


def empty_ptr():
    var arr = Array[Int, 0](fill=0)
    # CHECK: [[@LINE+2]]:12: error: invalid call to 'ptr': violated constraint
    # CHECK: note: constraint declared here evaluated to False{{.*}}: `ptr()` requires a non-empty `Array`
    _ = arr.ptr()


def unproven_ptr[n: Int](arr: Array[Int, n]):
    # CHECK: [[@LINE+1]]:12: error: invalid call to 'ptr': lacking evidence to prove correctness
    _ = arr.ptr()


def main():
    empty_ptr()
    unproven_ptr(Array[Int, 1](fill=0))
