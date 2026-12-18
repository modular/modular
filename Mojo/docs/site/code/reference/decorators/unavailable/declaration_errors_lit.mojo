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
# Tests for reference/decorators/unavailable.mdx: the declaration rules.
#
# RUN: not %mojo-build %s -o %t 2>&1 | FileCheck %s

# CHECK-DAG: error: unexpected function body in @unavailable function declaration
# CHECK-DAG: error: @unavailable can only be applied to functions and methods
# CHECK-DAG: error: @unavailable requires a reason message or a replacement symbol
# CHECK-DAG: error: cannot reference unknown value 'nowhere'
# CHECK-DAG: error: @unavailable and @deprecated cannot be used together


@unavailable("a body other than ...")
def has_body() -> Int:
    return 1


@unavailable("structs can't be unavailable")
struct OldRecord:
    pass


@unavailable
def bare() -> Int:
    ...


@unavailable(use=nowhere)
def unknown_target() -> Int:
    ...


@unavailable("gone")
@deprecated("old")
def both() -> Int:
    ...


def main():
    pass
