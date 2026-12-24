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
# Tests for reference/decorators/unavailable.mdx: every use of an
# unavailable function is an error, with the message or the replacement.
#
# RUN: not %mojo-build %s -o %t 2>&1 | FileCheck %s

# CHECK-DAG: error: `len(String/StringSpan)` is not supported
# CHECK-DAG: error: A Handle is always valid, so Bool(handle) isn't meaningful
# CHECK-DAG: error: 'size' is unavailable, use 'item_count' instead
# CHECK-DAG: error: no longer callable by reference
# CHECK-DAG: error: Money doesn't support +; use add()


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


struct Inventory:
    var items: List[String]

    def __init__(out self):
        self.items = ["bolts", "nuts"]

    def item_count(self) -> Int:
        return len(self.items)

    @unavailable(use=item_count)
    def size(self) -> Int:
        ...


@unavailable("no longer callable by reference")
def old_handler() -> Int:
    ...


struct Money:
    var cents: Int

    def __init__(out self, cents: Int):
        self.cents = cents

    @unavailable("Money doesn't support +; use add()")
    def __add__(self, other: Self) -> Self:
        ...


def main():
    var name = String("Zoë")
    _ = len(name)  # the standard library's String.__len__ signpost
    var log = Handle(3)
    if log:  # an implicit call to __bool__()
        print("open")
    _ = Inventory().size()
    var handler = old_handler  # a reference, not a call
    _ = Money(1) + Money(2)  # operator syntax
