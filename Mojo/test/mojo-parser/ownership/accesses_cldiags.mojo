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
