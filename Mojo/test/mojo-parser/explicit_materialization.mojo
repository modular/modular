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

# RUN: %parse-mojo-isolated %s -verify-diagnostics


struct NonEM(Movable where False):
    def __init__(out self):
        pass

    def method(self):
        pass


struct Foo[v: NonEM](Movable where False):
    def __init__(out self):
        pass

    def method(self):
        pass


def func(x: NonEM = NonEM()):
    pass


def main():
    # This should not raise a warning.
    func()

    comptime x = NonEM()
    # This should.
    # expected-error@+2 {{cannot materialize comptime value of type 'NonEM' to runtime because it is not 'ImplicitlyCopyable'}}
    # expected-note@+1 {{use 'materialize' to materialize into a mutable stack object}}
    func(x)



struct TrivialTable(Copyable):
    def __init__(out self):
        pass


struct NonTrivialTable(Copyable):
    def __init__(out self):
        pass

    def __init__(out self, *, copy: Self):
        pass


def take_table(t: TrivialTable):
    pass


def take_non_trivial(t: NonTrivialTable):
    pass


def trivial_table():
    comptime table = TrivialTable()
    # expected-error@+3 {{cannot materialize comptime value of type 'TrivialTable' to runtime because it is not 'ImplicitlyCopyable'}}
    # expected-note@+2 {{use 'materialize' to materialize into a mutable stack object}}
    # expected-note@+1 {{or use 'global_constant' to materialize into global constant memory}}
    take_table(table)


def non_trivial_table():
    comptime table = NonTrivialTable()
    # expected-error@+2 {{cannot materialize comptime value of type 'NonTrivialTable' to runtime because it is not 'ImplicitlyCopyable'}}
    # expected-note@+1 {{use 'materialize' to materialize into a mutable stack object}}
    take_non_trivial(table)
