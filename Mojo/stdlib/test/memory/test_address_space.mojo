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

from std.memory import AddressSpace
from test_utils import check_write_to
from std.testing import assert_equal, TestSuite


comptime ADDRESS_SPACE_STRINGS = [
    (AddressSpace.generic, "AddressSpace.GENERIC"),
    (AddressSpace.global, "AddressSpace.GLOBAL"),
    (AddressSpace.shared, "AddressSpace.SHARED"),
    (AddressSpace.constant, "AddressSpace.CONSTANT"),
    (AddressSpace.local, "AddressSpace.LOCAL"),
    (AddressSpace.shared_cluster, "AddressSpace.SHARED_CLUSTER"),
    (AddressSpace(42), "AddressSpace(42)"),
]


def test_address_space_write_to() raises:
    for address_space, expected in materialize[ADDRESS_SPACE_STRINGS]():
        check_write_to(address_space, expected=expected, is_repr=False)


def test_address_space_write_repr_to() raises:
    for address_space, expected in materialize[ADDRESS_SPACE_STRINGS]():
        check_write_to(address_space, expected=expected, is_repr=True)


def test_address_space_named_values() raises:
    # The built-in GPU address spaces resolve to their fixed ABI values and are
    # not shadowed by the target-extensible `__getattr_param__` lookup that
    # backs target-specific names.
    assert_equal(Int(AddressSpace.generic), 0)
    assert_equal(Int(AddressSpace.global), 1)
    assert_equal(Int(AddressSpace.shared), 3)
    assert_equal(Int(AddressSpace.constant), 4)
    assert_equal(Int(AddressSpace.local), 5)
    assert_equal(Int(AddressSpace.shared_cluster), 7)
    assert_equal(Int(AddressSpace.buffer_resource), 8)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
