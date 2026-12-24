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

# A copy into or out of a non-default address space must be trivial. In generic
# code, the `where` clauses of the function can prove that it is.


def take[T: ImplicitlyCopyable](value: T):
    pass


def copy_out[
    T: ImplicitlyCopyable, AS: AddressSpace
](ref[AS] x: T) -> T where downcast[T, Copyable].__unsafe_is_trivially_copyable:
    take(x)
    return x


def copy_in[
    T: ImplicitlyCopyable, o: Origin[mut=True], AS: AddressSpace
](ref[o, AS] dst: T, src: T) where downcast[
    T, Copyable
].__unsafe_is_trivially_copyable:
    dst = src


def copy_out_conjunction[
    T: ImplicitlyCopyable, AS: AddressSpace
](ref[AS] x: T) -> T where conforms_to(T, Copyable) and downcast[
    T, Copyable
].__unsafe_is_trivially_copyable:
    return x


def copy_out_trivial_register_passable[
    T: ImplicitlyCopyable, AS: AddressSpace
](ref[AS] x: T) -> T where conforms_to(T, TrivialRegisterPassable):
    return x


comptime Field = ImplicitlyCopyable & Deinitable


struct Pair[A: Field, B: Field](ImplicitlyCopyable):
    var a: Self.A
    var b: Self.B


# The copy constructor of `Pair` is trivial when the copy constructors of both
# fields are trivial.
def copy_out_pair[
    A: Field, B: Field, AS: AddressSpace
](ref[AS] x: Pair[A, B]) -> Pair[A, B] where downcast[
    A, Copyable
].__unsafe_is_trivially_copyable and downcast[B, Copyable].__unsafe_is_trivially_copyable:
    return x


def copy_out_pair_unproven[
    A: Field, B: Field, AS: AddressSpace
](ref[AS] x: Pair[A, B]) where downcast[A, Copyable].__unsafe_is_trivially_copyable:
    # expected-error @+1 {{non-implicitly trivially copyable value cannot be copied from a non-default address space}}
    take(x)


comptime _Trivial[T: ImplicitlyCopyable & Deinitable] = (
    T.__unsafe_is_trivially_copyable and T.__unsafe_is_trivially_deinitable
)


# A short-circuit `and` under `not` is still a conjunction for the prover, so
# the else arm knows both operands.
def copy_in_else_of_negated_conjunction[
    T: ImplicitlyCopyable & Deinitable, o: MutOrigin
](p: Pointer[T, o, address_space=.shared], value: T):
    comptime if not (
        T.__unsafe_is_trivially_copyable and T.__unsafe_is_trivially_deinitable
    ):
        pass
    else:
        p[] = value


def copy_in_else_of_negated_alias[
    T: ImplicitlyCopyable & Deinitable, o: MutOrigin
](p: Pointer[T, o, address_space=.shared], value: T):
    comptime if not _Trivial[T]:
        pass
    else:
        p[] = value


def copy_out_unproven[T: ImplicitlyCopyable, AS: AddressSpace](ref[AS] x: T):
    # expected-error @+1 {{non-implicitly trivially copyable value cannot be copied from a non-default address space}}
    take(x)


struct Token(Movable, RegisterPassable):
    var id: Int

    def __init__(out self, id: Int):
        self.id = id


# MOCO-5726: Moving an owned register-passable value into a non-default address
# space is a plain store, so it needs no copy.
def move_in_concrete[
    o: Origin[mut=True], AS: AddressSpace
](ref[o, AS] dst: Token):
    dst = Token(1)


def move_in_generic[
    T: RegisterPassable & Deinitable, o: Origin[mut=True], AS: AddressSpace
](ref[o, AS] dst: T, var src: T) where T.__unsafe_is_trivially_deinitable:
    dst = src^


def copy_in_borrowed_register_passable[
    T: RegisterPassable, o: Origin[mut=True], AS: AddressSpace
](ref[o, AS] dst: T, src: T):
    # expected-error @+1 {{cannot be copied or moved into a non-default address space}}
    dst = src


def copy_in_unproven[
    T: ImplicitlyCopyable, o: Origin[mut=True], AS: AddressSpace
](ref[o, AS] dst: T, src: T):
    # expected-error @+1 {{cannot be copied or moved into a non-default address space}}
    dst = src


# Each disjunct proves the copy trivial, but the prover does not split a
# disjunction in the assumptions into cases.
def copy_out_disjunction[
    T: ImplicitlyCopyable, AS: AddressSpace
](ref[AS] x: T) where conforms_to(T, TrivialRegisterPassable) or downcast[
    T, Copyable
].__unsafe_is_trivially_copyable:
    # FIXME: MOCO-5482.
    # expected-error @+1 {{non-implicitly trivially copyable value cannot be copied from a non-default address space}}
    take(x)


# MOCO-5730: Only a proven trivial move may consume the source.
def move_out[
    T: Movable, o: MutOrigin
](p: Pointer[T, o, address_space=.shared]) -> T where downcast[
    T, Movable
].__unsafe_is_trivially_movable:
    return __unsafe_assume_referent_lifetime[
        __mlir_attr.`#lit.referent_lifetime_mode<take_ownership>`
    ](p._mlir_value)


def move_out_unproven[T: Movable, o: MutOrigin](
    p: Pointer[T, o, address_space=.shared],
) -> T:
    # expected-error @+1 {{non-trivially movable value cannot be moved from a non-default address space}}
    return __unsafe_assume_referent_lifetime[
        __mlir_attr.`#lit.referent_lifetime_mode<take_ownership>`
    ](p._mlir_value)
