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
# This file only tests the debug_assert function
#
# ===----------------------------------------------------------------------=== #


from std.reflection import source_location


# CHECK-LABEL: test_ok
def main():
    print("== test_ok")
    # CHECK: test_debug_assert_warning.mojo:[[@LINE+1]]:17: Assert Error: failed, but we don't terminate
    debug_assert(False, "failed, but we don't terminate")
    # CHECK: test_debug_assert_warning.mojo:[[@LINE+1]]:17: Assert Error: also failed, but in a Boolable
    debug_assert(Bool(0), Error("also failed, but in a Boolable"))

    # A no-message assertion must report the caller's location.
    var zero = 0

    def is_positive() {zero} -> Bool:
        return zero > 0

    # CHECK: test_debug_assert_warning.mojo:[[@LINE+1]]:17: Assert Error: assertion failed
    assert zero > 0
    # CHECK: test_debug_assert_warning.mojo:[[@LINE+1]]:17: Assert Error: assertion failed
    debug_assert(is_positive)

    # A closure with a string literal message, then closures that report an
    # explicit location instead of their own.
    # CHECK: test_debug_assert_warning.mojo:[[@LINE+1]]:17: Assert Error: closure literal
    debug_assert(is_positive, "closure literal")
    # CHECK: test_debug_assert_warning.mojo:[[#HERE:@LINE+1]]:{{[0-9]+}}: Assert Error: closure literal at a location
    var here = source_location()
    debug_assert(is_positive, "closure literal at a location", location=here)
    # CHECK: test_debug_assert_warning.mojo:[[#HERE]]:{{[0-9]+}}: Assert Error: closure value 0 at a location
    debug_assert(
        is_positive, "closure value ", zero, " at a location", location=here
    )
    # CHECK: test_debug_assert_warning.mojo:[[#HERE]]:{{[0-9]+}}: Assert Error: assertion failed
    debug_assert(is_positive, location=here)
    # CHECK: is reached
    print("is reached")
