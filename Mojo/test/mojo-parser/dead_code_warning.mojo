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


def use(a: Int):
    pass


def use(a: StaticString):
    pass


def test():
    # True dead code - check for warnings
    # expected-warning @+1 {{unreachable code on right side of 'False and ...'}}
    use(0 and 0)
    # expected-warning @+1 {{unreachable code on right side of 'False and ...'}}
    use(0 and 1)
    # expected-warning @+1 {{unreachable code on right side of 'True or ...'}}
    use(1 or 0)
    # expected-warning @+1 {{unreachable code on right side of 'True or ...'}}
    use(1 or 1)

    # expected-warning @+1 {{right hand side expression of 'if True' is dead}}
    use(1 if 1 else 0)
    # expected-warning @+1 {{left hand side expression of 'if False' is dead}}
    use(1 if 0 else 0)

    # expected-warning @+1 {{'if' condition always evaluates to 'False'; 'if' branch is unreachable}}
    if 0:
        use("dead")
    # expected-warning @+1 {{'if' condition always evaluates to 'False'; 'if' branch is unreachable}}
    elif 0:
        use("dead elif")
    # expected-warning @+1 {{'if' condition always evaluates to 'True'; 'else' branch is unreachable}}
    elif 1:
        use("live elif")
    else:
        use("dead else")

    # No dead user code, but still constant branch conditions
    # expected-warning @+1 {{constant value on left side of 'False or ...'}}
    use(0 or 0)
    # expected-warning @+1 {{constant value on left side of 'False or ...'}}
    use(0 or 1)
    # expected-warning @+1 {{constant value on left side of 'True and ...'}}
    use(1 and 0)
    # expected-warning @+1 {{constant value on left side of 'True and ...'}}
    use(1 and 1)


def raising_int() raises -> Int:
    return 1


def raising_bool() raises -> Bool:
    return True


# Dead code inside a try body may contain raises. Erasing it must also drop
# those raises from the try, so the except clause does not refer to them.
def only_dead_raise_in_try() -> Int:
    try:
        # expected-warning @+1 {{'if' condition always evaluates to 'False'; 'if' branch is unreachable}}
        if 0:
            _ = raising_int()
    except e:
        pass
    return 0


# A raising function's error slot must survive erasing dead code before a
# raise.
def raise_after_dead_code() raises:
    # expected-warning @+1 {{'if' condition always evaluates to 'False'; 'if' branch is unreachable}}
    if 0:
        pass
    raise Error()


@fieldwise_init
struct FlagError:
    var flag: Bool


# The raise statement's error slot exists before its operand erases the dead
# raise inside it.
def dead_raise_in_raise_operand():
    try:
        # expected-warning @+1 {{unreachable code on right side of 'False and ...'}}
        raise FlagError(0 and raising_bool())
    except e:
        pass


def dead_raise_in_try(x: Int) -> Int:
    try:
        # expected-warning @+1 {{'if' condition always evaluates to 'False'; 'if' branch is unreachable}}
        if 0:
            _ = raising_int()
        # expected-warning @+1 {{'if' condition always evaluates to 'False'; 'if' branch is unreachable}}
        elif 0:
            _ = raising_int()
        else:
            _ = raising_int()
        # expected-warning @+1 {{unreachable code on right side of 'False and ...'}}
        _ = 0 and raising_bool()
        match x:
            case _:
                pass
            # expected-warning @+1 {{case is unreachable; previous cases cover every value of the match subject}}
            case 1:
                _ = raising_int()
    except e:
        pass
    return 0
