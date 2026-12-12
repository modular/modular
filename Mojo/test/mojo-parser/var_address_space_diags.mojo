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

# RUN: %parse-mojo-isolated -verify-diagnostics %s

from std.traits import is_trivially_deinitable


def bad_decorator_arguments():
    @__address_space  # expected-error {{@__address_space takes a single positional 'AddressSpace' argument}}
    var a: Int = 0

    @__address_space(.shared, .local)  # expected-error {{@__address_space takes a single positional 'AddressSpace' argument}}
    var b: Int = 0

    @__address_space(space=.shared)  # expected-error {{@__address_space takes a single positional 'AddressSpace' argument}}
    var c: Int = 0

    @__address_space(.shared)
    @__address_space(.local)  # expected-error {{@__address_space is specified more than once; remove the duplicate}}
    var d: Int = 0


def not_an_address_space():
    @__address_space("shared")  # expected-error {{cannot implicitly convert}}
    var a: Int = 0


def unsupported_statement_shape():
    @__address_space(.shared)
    var a, b = 1, 2  # expected-error {{@__address_space only applies to a 'var' that declares a single name}}


def other_decorators():
    @__address_space(.shared)
    @not_good
    var a: Int = 0  # expected-error {{'var' statement in function body does not support decorators; remove the decorator}}


struct HasField:
    @__address_space(.shared)  # expected-error {{struct fields can't have an address space; put @__address_space on the 'var' that holds the struct}}
    var x: Int


def use_field(h: HasField):
    pass


@__address_space(.shared)  # expected-error {{@__address_space only applies to a 'var' in a function body}}
def decorated_function():
    @__address_space(.shared)  # expected-error {{@__address_space only applies to a 'var' in a function body}}
    def nested():
        pass


@__address_space(.shared)  # expected-error {{@__address_space only applies to a 'var' in a function body}}
struct DecoratedStruct:
    var x: Int


def use_decorated_struct(s: DecoratedStruct):
    pass


struct SharedOnly:
    var x: Int

    # expected-note @below @times(4) {{function declared here}}
    def __init__(out[AddressSpace.shared] self):
        self.x = 0


def wrong_address_space_for_initializer[addr_space: AddressSpace]():
    var a = SharedOnly()  # expected-error {{invalid initialization: cannot initialize a value in address space '0' with an initializer for address space '2'}}

    @__address_space(.local)
    var b = SharedOnly()  # expected-error {{invalid initialization: cannot initialize a value in address space '4' with an initializer for address space '2'}}

    @__address_space(addr_space)
    var c = SharedOnly()  # expected-error {{invalid initialization: cannot initialize a value in address space 'addr_space' with an initializer for address space '2'}}


def match_on_constructed_subject():
    # The subject is a temporary in the default address space.
    match SharedOnly():  # expected-error {{invalid initialization: cannot initialize a value in address space '0' with an initializer for address space '2'}}
        case var y:
            _ = y.x


def match_copies_out_of_shared():
    @__address_space(.shared)
    var s = SharedOnly()
    match s:
        case var y:  # expected-error {{value of type 'SharedOnly' cannot be implicitly copied, it does not conform to 'ImplicitlyCopyable'}}
            _ = y.x


struct CopyableAnywhere(ImplicitlyCopyable):
    var x: Int

    def __init__[addr_space: AddressSpace](out[addr_space] self):
        self.x = 0

    def __init__(out self, *, copy: Self):
        self.x = copy.x


def implicit_copy_out_of_shared():
    @__address_space(.shared)
    var s = CopyableAnywhere()
    match s:
        case var y:  # expected-error {{non-implicitly trivially copyable value cannot be copied from a non-default address space}}
            _ = y.x

    var z = s  # expected-error {{non-implicitly trivially copyable value cannot be copied from a non-default address space}}
    _ = z.x


# expected-note @below @times(2) {{function declared here}}
def takes_local(ref[_, AddressSpace.local] x: CopyableAnywhere):
    pass


def wrong_address_space_for_argument[addr_space: AddressSpace]():
    @__address_space(.shared)
    var s = CopyableAnywhere()
    # expected-error @below {{invalid call to 'takes_local': value passed to 'x' cannot be converted from 'CopyableAnywhere' to ref 'CopyableAnywhere'}}
    # expected-note @below {{operand address space '2' doesn't match expected address space '4'}}
    takes_local(s)

    @__address_space(addr_space)
    var p = CopyableAnywhere()
    # expected-error @below {{invalid call to 'takes_local': value passed to 'x' cannot be converted from 'CopyableAnywhere' to ref 'CopyableAnywhere'}}
    # expected-note @below {{operand address space 'addr_space' doesn't match expected address space '4'}}
    takes_local(p)


struct HasDeinit:
    var x: Int

    def __deinit__(deinit self):
        pass


struct LinearOnly(Deinitable where False else "LinearOnly must be consumed"):
    var x: Int


def non_trivial_deinit_in_address_space():
    @__address_space(.shared)
    var a: HasDeinit  # expected-error {{variable 'a' in address space '2' must have a trivially deinitable type, not 'HasDeinit'}}

    @__address_space(.shared)
    var b: Int

    @__address_space(.shared)
    var c: LinearOnly  # expected-error {{variable 'c' in address space '2' must have a trivially deinitable type, not 'LinearOnly'}}

    var d: HasDeinit


def generic_type_needs_where_clause[T: Deinitable]():
    @__address_space(.shared)
    var a: T  # expected-error {{variable 'a' in address space '2' must have a trivially deinitable type; add 'where is_trivially_deinitable[T]'}}


def generic_any_type_needs_where_clause[T: AnyType]():
    @__address_space(.shared)
    var a: T  # expected-error {{variable 'a' in address space '2' must have a trivially deinitable type; add 'where is_trivially_deinitable[T]'}}


def generic_type_with_where_clause[
    T: Deinitable
]() where is_trivially_deinitable[T]:
    @__address_space(.shared)
    var a: T


def generic_address_space[addr_space: AddressSpace]():
    @__address_space(addr_space)
    var a: Int

    @__address_space(addr_space)
    var b: HasDeinit  # expected-error {{variable 'b' in address space 'addr_space' must have a trivially deinitable type, not 'HasDeinit'}}


struct GlobalOnly(TrivialRegisterPassable):
    var value: Int

    def __init__[addr_space: AddressSpace](out[addr_space] self):
        self.value = 0

    def get(self) -> Int:
        return 0

    # expected-note @below {{cannot prove constraint for candidate}}
    def get[
        AS: AddressSpace
    ](ref[_, AS] self) -> Int where AS == AddressSpace.global:  # expected-note {{constraint declared here needs evidence for '(addr_space == AddressSpace.global)'}}
        return 1


# The 'ref' overload is preferred over the 'imm self' overload, which copies
# the value out of its address space. The where clause cannot be decided for a
# parametric address space.
def where_clause_needs_evidence[addr_space: AddressSpace]():
    @__address_space(addr_space)
    var g = GlobalOnly()
    # expected-error @below {{invalid call to 'get': lacking evidence to prove correctness}}
    # expected-note @below {{provide evidence for the constraint here to aid in candidate selection}}
    _ = g.get()
