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

from std.reflection import reflect


# start-conversion-types
@fieldwise_init
struct Narrow(Copyable, Writable):
    var code: Int


@fieldwise_init
struct Wide(Copyable, Writable):
    var msg: String

    @implicit
    def __init__(out self, err: Narrow):
        self.msg = String(t"widened {err.code}")
        # end-conversion-types


@fieldwise_init
struct LeftError(Copyable, Writable):
    var code: Int


@fieldwise_init
struct RightError(Copyable, Writable):
    var code: Int


# Both LeftError and RightError convert to Target, but not to each other.
@fieldwise_init
struct Target(Copyable, Writable):
    var msg: String

    @implicit
    def __init__(out self, err: LeftError):
        self.msg = String("from left ", err.code)

    @implicit
    def __init__(out self, err: RightError):
        self.msg = String("from right ", err.code)


# Narrow converts to Merger, but Merger also defines `__merge_with__()`.
@fieldwise_init
struct Merger(Copyable, Writable):
    var code: Int

    @implicit
    def __init__(out self, err: Narrow):
        self.code = err.code

    def __merge_with__[other_type: type_of(Narrow)](self) -> Merger:
        return self.copy()


def raise_narrow() raises Narrow:
    raise Narrow(7)


def raise_wide() raises Wide:
    raise Wide("wide")


def raise_left() raises LeftError:
    raise LeftError(1)


def raise_right() raises RightError:
    raise RightError(2)


def raise_target() raises Target:
    raise Target("target")


def raise_merger() raises Merger:
    raise Merger(3)


def raise_int() raises Int:
    raise 5


def raise_float() raises Float64:
    raise 2.5


def maybe() -> Bool:
    return False


# start-typed-handler-converts
def typed_handler_converts():
    try:
        raise_narrow()
    except Wide as e:
        # The Narrow error converts to Wide before the clause runs.
        print("Wide handler:", e.msg)
        # end-typed-handler-converts


# start-merge-one-way
def merge_one_way():
    try:
        if maybe():
            raise_wide()
        raise_narrow()
    except as e:
        # Narrow converts to Wide, so e is a Wide.
        print("Merged:", reflect[type_of(e)].name(), e.msg)
        # end-merge-one-way


# start-merge-no-common-type
def merge_no_common_type():
    try:
        if maybe():
            raise_left()
        raise_right()
    except as e:
        # Neither type converts to the other, so e is an Error.
        print("Merged:", reflect[type_of(e)].name(), e)
        # end-merge-no-common-type


def merge_order_target_first():
    try:
        if maybe():
            raise_left()
        if maybe():
            raise_target()
        raise_right()
    except as e:
        print("Left, Target, Right:", reflect[type_of(e)].name(), e)


def merge_order_target_last():
    try:
        if maybe():
            raise_left()
        if maybe():
            raise_right()
        raise_target()
    except as e:
        print("Left, Right, Target:", reflect[type_of(e)].name(), e)


def typed_handler_as_common_type():
    try:
        if maybe():
            raise_left()
        raise_right()
    except Target as e:
        print("Target handler:", e.msg)


def merge_with_blocks_merge():
    try:
        if maybe():
            raise_merger()
        raise_narrow()
    except as e:
        print("Merged:", reflect[type_of(e)].name(), e)


def typed_handler_ignores_merge_with():
    try:
        raise_narrow()
    except Merger as e:
        print("Merger handler:", e.code)


def merge_int_float():
    try:
        if maybe():
            raise_int()
        raise_float()
    except as e:
        print("Merged:", reflect[type_of(e)].name(), e)


# start-propagate-converts
def inner() raises Narrow:
    raise Narrow(9)


def outer() raises Wide:
    inner()  # The Narrow error converts to Wide as it propagates.
    # end-propagate-converts


def propagate_converts():
    try:
        outer()
    except as e:
        print("Propagated:", reflect[type_of(e)].name(), e.msg)


def main():
    # CHECK: Wide handler: widened 7
    typed_handler_converts()
    # CHECK: Merged: {{.*}}Wide widened 7
    merge_one_way()
    # CHECK: Merged: std.builtin.error.Error RightError(code=2)
    merge_no_common_type()
    # The merge folds the raised types pairwise in source order, so the same
    # three types merge differently depending on where Target appears.
    # CHECK: Left, Target, Right: {{.*}}Target Target(msg=from right 2)
    merge_order_target_first()
    # CHECK: Left, Right, Target: std.builtin.error.Error Target(msg=target)
    merge_order_target_last()
    # CHECK: Target handler: from right 2
    typed_handler_as_common_type()
    # A `__merge_with__()` method disables merging; the clause gets an Error.
    # CHECK: Merged: std.builtin.error.Error Narrow(code=7)
    merge_with_blocks_merge()
    # CHECK: Merger handler: 7
    typed_handler_ignores_merge_with()
    # Int doesn't implicitly convert to Float64, so the merge falls back to
    # Error.
    # CHECK: Merged: std.builtin.error.Error 2.5
    merge_int_float()
    # CHECK: Propagated: {{.*}}Wide widened 9
    propagate_converts()
