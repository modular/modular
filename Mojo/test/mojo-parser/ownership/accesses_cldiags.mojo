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

# RUN: %parse-mojo-isolated %s -mlir-print-debuginfo | kgen-opt -lower-semantic-cf -check-lifetimes -verify-parameters -verify-diagnostics

def mutate_through_pointer[origin: MutOrigin](ptr: Pointer[Int, origin]):
    ptr[] = 0

def observe_ref(ref value: Int):
    _ = value

# ===----------------------------------------------------------------------=== #
# Explicit access contracts are enforced in function bodies.

@fieldwise_init
struct AccessPair:
    var first: Int
    var second: Int


def reject_argument_read(mut value: Int) __accesses(none value):
    # expected-error @below {{function access contract does not permit reading origin}}
    _ = value


def reject_transitive_argument_read(
    mut value: Int,
) __accesses(none value):
    # expected-error @below {{function access contract does not permit reading origin}}
    observe_ref(value)


def reject_argument_mutation(mut value: Int) __accesses(imm value):
    # expected-error @below {{function access contract does not permit mutating origin}}
    value = 1


def enforce_field_accesses(
    mut pair: AccessPair,
) __accesses(imm pair.first, mut pair.second):
    _ = pair.first
    pair.second = 1
    # expected-error @below {{function access contract does not permit mutating origin}}
    pair.first = 2
    # expected-error @below {{function access contract does not permit reading origin}}
    _ = pair


def reject_pointee_read[origin: MutOrigin](
    ptr: Pointer[Int, origin],
) __accesses(none origin):
    _ = ptr
    # expected-error @below {{function access contract does not permit reading origin}}
    _ = ptr[]


def reject_pointee_mutation[origin: MutOrigin](
    ptr: Pointer[Int, origin],
) __accesses(imm origin):
    # expected-error @below {{function access contract does not permit mutating origin}}
    ptr[] = 1


def reject_transitive_pointee_mutation[origin: MutOrigin](
    ptr: Pointer[Int, origin],
) __accesses(imm origin):
    # expected-error @below {{function access contract does not permit mutating origin}}
    mutate_through_pointer(ptr)


# Read-none permits reading the pointer value, but not its pointee.
def reject_nested_read[origin: MutOrigin](
    ptr: Pointer[Int, origin],
) __accesses(nested_origins=.read_none):
    _ = ptr
    # expected-error @below {{the enclosing function's '__accesses(nested_origins=.read_none)' clause disallows access to origin 'origin'}}
    _ = ptr[]


# Read-only permits a pointee read and a write to argument storage, but not
# a pointee write, whether direct or through a call.
def reject_nested_mutation[origin: MutOrigin](
    ptr: Pointer[Int, origin],
    mut count: Int,
) __accesses(nested_origins=.read_only):
    count = ptr[]
    # expected-error @below {{the enclosing function's '__accesses(nested_origins=.read_only)' clause disallows mutation of origin 'origin'}}
    ptr[] = 1
    # expected-error @below {{the enclosing function's '__accesses(nested_origins=.read_only)' clause disallows mutation of origin 'origin'}}
    mutate_through_pointer(ptr)


# A symbolic mode may specialize to read-none, so an unconditional read fails.
def reject_symbolic_pointee_read[mode: NestedOriginAccess, origin: MutOrigin](
    ptr: Pointer[Int, origin],
) __accesses(nested_origins=mode):
    # expected-error @below {{the enclosing function's parametric '__accesses(nested_origins=...)' clause disallows access to origin 'origin'}}
    _ = ptr[]


# Sized alone does not guarantee that len leaves nested origins untouched.
def reject_generic_len[T: Sized](
    value: T,
) -> Int __accesses(nested_origins=.read_none):
    # expected-error @below {{the enclosing function's '__accesses(nested_origins=.read_none)' clause disallows access to nested origins that the callee may reach through a generic argument}}
    return len(value)


# A generic wrapper can forward the same associated mode that len uses.
def forward_generic_len[T: Sized](
    value: T,
) -> Int __accesses(nested_origins=T.len_nested_access):
    return len(value)


# Span's len only reads its own storage, so this stronger contract works even
# when the span has a mutable backing origin.
def allow_span_len[origin: MutOrigin](
    value: Span[Int, origin],
) -> Int __accesses(nested_origins=.read_none):
    return len(value)


# Naming just the span's backing origin permits the same call.
def allow_span_len_by_origin[origin: MutOrigin](
    value: Span[Int, origin],
) -> Int __accesses(none value.origin):
    return len(value)


# This Sized implementation really does read through a nested origin.
struct PointeeSized[origin: MutOrigin](Sized):
    var ptr: Pointer[Int, Self.origin]
    comptime len_nested_access: NestedOriginAccess = .read_only

    def __len__(self) -> Int __accesses(nested_origins=Self.len_nested_access):
        return self.ptr[]


# A concrete len call can preserve, but cannot strengthen, that read-only mode.
def allow_pointee_len[origin: MutOrigin](
    value: PointeeSized[origin],
) -> Int __accesses(nested_origins=.read_only):
    return len(value)


# The same call violates a caller's read-none contract.
def reject_pointee_len[origin: MutOrigin](
    value: PointeeSized[origin],
) -> Int __accesses(nested_origins=.read_none):
    # expected-error @below {{the enclosing function's '__accesses(nested_origins=.read_none)' clause disallows access to origin 'origin'}}
    return len(value)


# A conforming method must prove its declared mode in its own body.
struct InvalidSized[origin: MutOrigin](Sized):
    var ptr: Pointer[Int, Self.origin]
    comptime len_nested_access: NestedOriginAccess = .read_none

    def __len__(self) -> Int __accesses(nested_origins=Self.len_nested_access):
        # expected-error @below {{the enclosing function's '__accesses(nested_origins=.read_none)' clause disallows access to origin 'origin'}}
        return self.ptr[]


struct ReadOnDrop[origin: MutOrigin]:
    var ptr: Pointer[Int, Self.origin]

    def __deinit__(deinit self) __accesses(imm Self.origin):
        _ = self.ptr[]


# A named restriction applies to implicit calls just as it does to explicit ones.
def reject_destructor_read[origin: MutOrigin](
    # expected-error @below {{implicit destruction of 'value' may access origin 'origin', which the enclosing function's access contract disallows}}
    var value: ReadOnDrop[origin],
) __accesses(none origin):
    pass


# Destroying an owned opaque value may access an origin hidden in its type.
def reject_hidden_destructor[T: Deinitable](
    # expected-error @below {{implicit destruction of 'value' may access nested origins, which the enclosing function's '__accesses(nested_origins=.read_none)' clause disallows}}
    var value: T,
) __accesses(nested_origins=.read_none):
    pass


trait TrivialWorkItem(TrivialRegisterPassable):
    pass


# The synthesized destructor and move initializer must not introduce a
# destructor call for a field whose trait bound guarantees trivial destruction.
struct TrivialWorkSlot[T: TrivialWorkItem, origin: MutOrigin](
    TrivialRegisterPassable
):
    var ptr: Pointer[Self.T, Self.origin]
    var value: Self.T


def allow_trivial_destructor[T: TrivialWorkItem](
    var value: T,
) __accesses(nested_origins=.read_none):
    pass


# A read-only body also needs a guarantee that cleanup does not mutate origins.
def reject_destructor_mutation[T: Deinitable](
    # expected-error @below {{implicit destruction of 'value' may mutate nested origins, which the enclosing function's '__accesses(nested_origins=.read_only)' clause disallows}}
    var value: T,
) __accesses(nested_origins=.read_only):
    pass


def read_type_pack[*Ts: AnyType](*values: *Ts):
    pass


# Opaque type-pack elements can also hide origins from the verifier.
def reject_hidden_pack_read[*Ts: AnyType](
    *values: *Ts,
) __accesses(nested_origins=.read_none):
    # expected-error @below {{the enclosing function's '__accesses(nested_origins=.read_none)' clause disallows access to nested origins that the callee may reach through a generic argument}}
    read_type_pack(*values)


# Both legacy unsafe modes skip verification, even if the body breaks the promise.
@__unsafe_nested_origins_read_none
def unchecked_nested_read[origin: MutOrigin](ptr: Pointer[Int, origin]):
    _ = ptr[]


@__unsafe_nested_origins_read_only
def unchecked_nested_mutation[origin: MutOrigin](ptr: Pointer[Int, origin]):
    ptr[] = 1


def clear(mut subject: Optional[Int]) -> Bool:
    subject = None
    return False


# Related to https://github.com/modular/modular/issues/7325.
# A failed guard must leave the subject intact for the next case.
def clear_subject_in_guard() -> Int:
    var subject = Optional(13)
    match subject:
    case .none:
        return 0
    # expected-note @+2 {{origin 'subject' is read-only here}}
    # expected-error @+1 {{cannot mutate origin 'subject' in a read-only access scope}}
    case .some(_) if clear(subject):
        return -1
    case .some(ref payload):
        return payload


def increment(mut value: Int) -> Bool:
    value += 1
    return True


def mutate_payload_in_guard(mut subject: Optional[Int]):
    match subject:
    # expected-note @+2 {{origin 'subject' is read-only here}}
    # expected-error @+1 {{cannot mutate origin 'subject["value"]' in a read-only access scope}}
    case .some(ref payload) if increment(payload):
        pass
    case _:
        pass


def allow_guard_to_read_and_mutate_other_storage(mut subject: Optional[Int]):
    var count = 0
    match subject:
    case .some(ref payload) if payload > 0 and increment(count):
        _ = clear(subject)
    case _:
        pass
