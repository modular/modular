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
from std.testing import assert_equal, assert_true


def main() raises:
    # start-init-optional
    # Two ways to initialize an Optional with a value
    var opt1 = Optional(5)
    var opt2: Optional[Int] = 5
    # Two ways to initialize an Optional with no value
    var opt3 = Optional[Int]()
    var opt4: Optional[Int] = None
    # end-init-optional
    assert_true(opt1)
    assert_equal(opt1.or_else(0), 5)
    assert_true(opt2)
    assert_true(not opt3)
    assert_true(not opt4)

    # start-optional-or-else
    var custom_greeting: Optional[String] = None
    print(custom_greeting.or_else("Hello"))  # Hello

    custom_greeting = "Ciao"
    print(custom_greeting.or_else("Hello"))  # Ciao
    # end-optional-or-else
    assert_equal(Optional[String]().or_else("Hello"), "Hello")
    assert_equal(custom_greeting.or_else("Hello"), "Ciao")

    # start-optional-pattern-matching
    if case .some(greeting) = custom_greeting:
        print(greeting)
        # end-optional-pattern-matching
        assert_equal(greeting, "Ciao")
    else:
        assert_true(False, "Expected a greeting")
