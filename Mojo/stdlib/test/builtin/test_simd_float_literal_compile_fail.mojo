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

# Test that a FloatLiteral is rejected during overload resolution for Int
# rather than selecting the Int overload and failing inside SIMD.__init__.


def take_int(value: Int) -> Int:
    return value


def main():
    # CHECK: error: invalid call to 'take_int'
    # CHECK-NOT: the SIMD type must be floating point
    _ = take_int(4.5)
