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

# A call that returns its result in memory can write it directly into the
# destination. The result type must then convert to the destination type, so a
# destination with a narrower origin is an error, as it is for a result that
# returns in a register. Related to MOCO-5644.


struct View[o: ImmOrigin](ImplicitlyCopyable):
    var ptr: Pointer[Int, Self.o]

    def __init__(out self, ref[Self.o] x: Int):
        self.ptr = Pointer(to=x)


struct RegisterView[o: ImmOrigin](TrivialRegisterPassable):
    var ptr: Pointer[Int, Self.o]

    def __init__(out self, ref[Self.o] x: Int):
        self.ptr = Pointer(to=x)


def identity[T: ImplicitlyCopyable](t: T) -> T:
    return t


def init_from_generic_result():
    var x = 42
    # expected-error @+1 {{cannot implicitly convert 'View[origin_of(x)]' value to 'View[ImmUnsafeUntrackedOrigin]': no implicit constructor found}}
    var untracked: View[ImmUnsafeUntrackedOrigin] = identity(View(x))


def assign_from_generic_result(mut untracked: View[ImmUnsafeUntrackedOrigin]):
    var x = 42
    # expected-error @+1 {{cannot implicitly convert 'View[origin_of(x)]' value to 'View[ImmUnsafeUntrackedOrigin]': no implicit constructor found}}
    untracked = identity(View(x))


def return_generic_result() -> View[ImmUnsafeUntrackedOrigin]:
    var x = 42
    # expected-error @+1 {{cannot implicitly convert 'View[origin_of(x)]' value to 'View[ImmUnsafeUntrackedOrigin]': no implicit constructor found}}
    return identity(View(x))


def return_generic_result_from_raising[
    o: ImmOrigin
](ref[o] x: Int) raises -> RegisterView[ImmUnsafeUntrackedOrigin]:
    # expected-error @+1 {{cannot implicitly convert 'RegisterView[o]' value to 'RegisterView[ImmUnsafeUntrackedOrigin]': no implicit constructor found}}
    return identity(RegisterView(x))


def narrow_origin_set[
    a: ImmOrigin, b: ImmOrigin
](view: View[origin_of(a, b)]) -> View[a]:
    # expected-error @+1 {{cannot implicitly convert 'View[origin_of(a, b)]' value to 'View[a]': no implicit constructor found}}
    return identity(view)


def widen_origin_set[
    a: ImmOrigin, b: ImmOrigin
](view: View[a]) -> View[origin_of(a, b)]:
    return identity(view)
