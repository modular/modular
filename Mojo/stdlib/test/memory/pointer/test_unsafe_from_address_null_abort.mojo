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
# `Pointer` is non-nullable, so on a CPU `unsafe_from_address` aborts on a
# runtime address of 0 in every build mode, not only under `-D ASSERT`.
#
# ===----------------------------------------------------------------------=== #

from std.testing import _assert_aborts, TestSuite


def test_null_address_aborts() raises:
    var address = 0

    def trigger() raises {address} -> None:
        _ = Pointer[Int, MutUnsafeUntrackedOrigin](unsafe_from_address=address)

    _assert_aborts(
        trigger,
        contains="cannot create a Pointer from address 0",
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
