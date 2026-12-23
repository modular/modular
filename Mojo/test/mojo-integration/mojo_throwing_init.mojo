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

# RUN: %mojo %s | FileCheck %s
# RUN: %mojo -debug-level full %s | FileCheck %s


struct MemType1(ImplicitlyCopyable):
    var value: Int

    @implicit
    def __init__(out self, v: Int):
        self.value = v

    def __init__(out self, *, copy: Self):
        self.value = copy.value + 1
        print("Copy to", self.value)

    def __deinit__(deinit self):
        print("MemType1(", self.value, ") destroyed")


struct PartialInitType:
    var mem1: MemType1
    var mem2: MemType1
    var mem3: MemType1
    var setTwice: MemType1

    def __init__(out self, cond: Int, other: MemType1) raises:
        self.mem1 = other
        self.mem2 = MemType1(2)

        if cond > 2:
            raise Error("bail on init")
        self.setTwice = MemType1(98)
        self.mem3 = MemType1(3)

    def __deinit__(deinit self):
        print("destroy PartialInitType")


struct DefaultFields[n: Int]:
    var count = Self.n + 1
    var label = "default"
    var values: List[Int] = {length = Self.n, fill = 2}

    def __init__(out self):
        pass

    def __init__(out self, label: String):
        self.label = label


@fieldwise_init
struct FieldwiseDefaults[n: Int]:
    var count = Self.n + 1
    var label: String
    var values: List[Int] = {length = Self.n, fill = 2}
    var code: Int


@fieldwise_init
struct AllDefaulted(TrivialRegisterPassable):
    var value = 42
    var flag = False


@fieldwise_init
struct TrailingDefaults:
    var required: Int
    var first = 2
    var last = 3


@fieldwise_init
struct Node(Deinitable, Movable):
    # Converting the list literal requires Self's Movable conformance.
    var children: List[Self] = []


@fieldwise_init
struct EmptyDefaultable(Defaultable):
    pass


def main():
    print("start")
    # CHECK: start
    # CHECK-NOT: destroy PartialInitType
    # CHECK-NEXT: Copy to 43
    # CHECK-NEXT: MemType1( 43 ) destroyed
    # CHECK-NEXT: MemType1( 2 ) destroyed
    # CHECK-NEXT: MemType1( 42 ) destroyed
    # CHECK-NOT: MemType1( 3 ) destroyed
    # CHECK-NEXT: bail on init
    # CHECK-NEXT: done
    try:
        var m = MemType1(42)
        _ = PartialInitType(3, m)
    except e:
        print(e)

    print("done")
    # CHECK-NEXT: 5 default 4
    # CHECK-NEXT: 8 override 7
    var defaults = DefaultFields[4]()
    print(defaults.count, defaults.label, len(defaults.values))
    var overridden = DefaultFields[7]("override")
    print(overridden.count, overridden.label, len(overridden.values))

    # CHECK-NEXT: 5 required 4 17
    # CHECK-NEXT: 9 named 7 19
    var mixed = FieldwiseDefaults[4](label="required", code=17)
    print(mixed.count, mixed.label, len(mixed.values), mixed.code)
    var custom = FieldwiseDefaults[7](code=19, count=9, label="named")
    print(custom.count, custom.label, len(custom.values), custom.code)
    # CHECK-NEXT: 42 21 True
    var positional = AllDefaulted(21, True)
    print(AllDefaulted().value, positional.value, positional.flag)

    # CHECK-NEXT: 1 4 3
    var trailing = TrailingDefaults(1, 4)
    print(trailing.required, trailing.first, trailing.last)

    # CHECK-NEXT: 0 1
    var leaf = Node()
    var parent = Node(children=[Node()])
    print(len(leaf.children), len(parent.children))

    _ = EmptyDefaultable()
