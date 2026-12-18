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
# Tests for reference/decorators/unavailable.mdx: every unavailable form on
# the page compiles when nothing uses it, and the replacements work.
#
# Compiler verified: 2026-12-16, Mojo 1.3.0.dev2026121017 (07012fe3)
# Last updated: 2026-12-16 (DOCS-3175: new suite)
#
# The errors each use and each declaration rule produce are in the
# *_lit.mojo files.
from std.testing import assert_equal


# --- Declare an unavailable method ---


struct Handle:
    var fd: Int

    def __init__(out self, fd: Int):
        self.fd = fd

    @unavailable(
        "A Handle is always valid, so Bool(handle) isn't meaningful. Use"
        " Optional[Handle] to model a missing handle."
    )
    def __bool__(self) -> Bool:
        ...


def test_handle_without_bool() raises:
    assert_equal(Handle(3).fd, 3)


# --- Point to a replacement ---


struct Inventory:
    var items: List[String]

    def __init__(out self):
        self.items = ["bolts", "nuts"]

    def item_count(self) -> Int:
        return len(self.items)

    @unavailable(use=item_count)
    def size(self) -> Int:
        ...


struct Limits:
    comptime max_items = 64

    # `use` can name a sibling comptime member.
    @unavailable(use=max_items)
    @staticmethod
    def max() -> Int:
        ...


def checksum_v2(data: Int) -> Int:
    return data * 31


# On a function outside a type, `use` names another declaration in scope.
@unavailable(use=checksum_v2)
def checksum(data: Int) -> Int:
    ...


@unavailable(reason="the keyword form")
def keyword_form() -> Int:
    ...


def test_replacements() raises:
    assert_equal(Inventory().item_count(), 2)
    assert_equal(Limits.max_items, 64)
    assert_equal(checksum_v2(7), 217)


# --- Rules ---


trait Shape:
    # Trait methods can be unavailable.
    @unavailable("use area_v2()")
    def area(self) -> Float64:
        ...


def main() raises:
    test_handle_without_bool()
    test_replacements()
