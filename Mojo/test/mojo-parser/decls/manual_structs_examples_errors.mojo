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


# expected-error @below {{has an explicitly declared fieldwise initializer}}
@fieldwise_init
struct DuplicateInitializer:
    var x: Int
    var y: Int

    # expected-note @below {{initializer declared here}}
    def __init__(out self, x: Int, y: Int):
        self.x = x
        self.y = y


# expected-error @below {{duplicate '@fieldwise_init' decorator}}
@fieldwise_init
@fieldwise_init("implicit")
struct DuplicateFieldwiseDecorator:
    var value: Int


@fieldwise_init
struct ReadOnlyMethod:
    var x: Int
    var y: Int

    def move_x(self, distance: Int):
        # expected-error @below {{expression must be mutable for in-place operator destination}}
        self.x += distance


@fieldwise_init
struct Point[T: Copyable & Deinitable]:
    var x: Self.T
    var y: Self.T


def main():
    var point = Point(1, 2)
    # expected-error @below {{cannot implicitly convert 'Point[FloatDyn]' value to 'Point[Int]': no implicit constructor found}}
    point = Point(1.5, 2.5)


struct MissingFieldTypeAndDefault:
    # expected-error @below {{struct field declaration must have a type or an initializer}}
    var value


struct DefaultScope:
    # expected-error @below {{use of unknown declaration 'self'}}
    var value = self.other
    var other: Int = 1


struct WrongDefaultType:
    # expected-error @below {{cannot implicitly convert}}
    var value: Int = "wrong"


struct ComptimePointerDefault:
    # expected-error @below {{cannot materialize compile-time value of type 'Pointer[UInt8, ComptimeOrigin]' to a runtime value}}
    # expected-note @below {{the type contains an origin referring to a compile-time value}}
    var ptr = String("hello").unsafe_ptr()


@fieldwise_init
# expected-note @below {{candidate not viable: missing required argument: 'move'}}
# expected-note @below {{def __init__(out self, *, deinit move: Self)}}
# expected-note @below {{candidate not viable: unexpected argument}}
# expected-note @below {{def __init__(out self, var first: Int, *, var optional: Int = Int(0), var required: Int, var last: Int = Int(1))}}
struct KeywordDefaultField:
    var first: Int
    var optional = 0
    var required: Int
    var last = 1


def pass_default_positionally():
    # expected-error @below {{no matching function in initialization}}
    _ = KeywordDefaultField(1, 2, required=3)


# expected-error @below {{has an explicitly declared fieldwise initializer}}
@fieldwise_init
struct DuplicateKeywordDefault:
    var optional = 0
    var required: Int

    # expected-note @below {{initializer declared here}}
    def __init__(out self, *, optional: Int, required: Int):
        self.optional = optional
        self.required = required


@fieldwise_init("implicit")
struct ImplicitDefaultField:
    var value = 0
