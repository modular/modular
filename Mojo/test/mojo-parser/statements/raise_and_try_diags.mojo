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

##===----------------------------------------------------------------------===##
# Raise
##===----------------------------------------------------------------------===##


# The conversion thunk for `RaisingConversionWitness` below is synthesized at
# the start of the module.
# expected-note @below {{or mark surrounding function as 'raises'}}
def raisingFunction() raises:
    pass


# expected-note @below {{or mark surrounding function as 'raises'}}
def callRaisingFunction():
    # expected-error @below {{cannot call function that may raise in a context that cannot raise}}
    # expected-note @below {{try surrounding the call in a 'try' block}}
    raisingFunction()


trait MakeFromInt(Copyable):
    @staticmethod
    def make(x: Int) -> Self:
        ...


trait RaisingMakeFromInt(Copyable):
    @staticmethod
    def make(x: Int) raises -> Self:
        ...


@fieldwise_init
struct ConversionSource(Copyable):
    var a: Int


# MOCO-5586:
# expected-error @below {{cannot call function that may raise in a context that cannot raise}}
# expected-note @below {{try surrounding the call in a 'try' block}}
struct RaisingConversionWitness(Copyable, MakeFromInt):
    var a: Int

    @implicit
    def __init__(out self, p: ConversionSource) raises:
        self.a = p.a

    # TODO: We should probably disallow this for the witness, it returns a
    # implicitly convertible result type rather than a directly match.
    @staticmethod
    def make(x: Int) -> ConversionSource:
        return ConversionSource(x)


def cannotReRaise() raises:
    # expected-error @below {{a bare 'raise' can only re-raise an error in an 'except' block; raise an explicit error value instead}}
    raise


def cannotRaise(err: Error):
    # expected-error @below {{'raise' requires a surrounding 'try' block or the enclosing function to declare 'raises'}}
    raise err


# Issue #12358
def raise_bad_type() raises:
    raise 42  # expected-error {{cannot implicitly convert 'IntLiteral[42]' value to 'Error'}}


def raises_arg(x: String) raises Pointer[String, origin_of(x)]:
    pass


struct OriginHolder(Movable):
    var str: String

    def __init__(out self):
        self.str = String()


# MOCO-3000
def origin_scope_example():
    try:
        var key = 42  # expected-note {{origin declared here}}
        # expected-error @+1 {{inferred error type 'Pointer[Int, origin_of(key)]' captures origin 'origin_of(key)' from within try body; it is not in scope in except body}}
        raise Pointer(to=key)
    except e:
        _ = e[]  # isn't valid.

    try:
        var str = String()  # expected-note {{origin declared here}}
        # expected-error @+1 {{inferred error type 'Pointer[String, origin_of(str)]' captures origin 'origin_of(str)' from within try body; it is not in scope in except body}}
        raises_arg(str)
    except e2:
        _ = e2[]  # isn't valid.

    try:
        # expected-error @below {{inferred error type 'Pointer[String, origin_of(__call_result_tmp__)]' captures origin of temporary from within try body; it is not in scope in except body}}
        # expected-note @below {{origin declared here}}
        raises_arg(String())
    except e3:
        _ = e3[]  # isn't valid.

    # An origin that refines one declared in the try body escapes just as the
    # one it refines does, so what the error type captures is its base.
    try:
        var holder = OriginHolder()  # expected-note {{origin declared here}}
        # expected-error @+1 {{inferred error type 'Pointer[String, origin_of(holder.str)]' captures origin 'origin_of(holder)' from within try body; it is not in scope in except body}}
        raise Pointer(to=holder.str)
    except e4:
        _ = e4[]  # isn't valid.


struct FirstError(ErrorConversionTrait):
    def __init__(out self):
        pass


struct SecondError(ErrorConversionTrait):
    def __init__(out self):
        pass


def raise_first() raises FirstError:
    raise FirstError()


def raise_second() raises SecondError:
    raise SecondError()


def unreachable_typed_handlers():
    try:
        raise_first()
    except Error:
        pass
    except FirstError:  # expected-warning {{unreachable 'except' clause}}
        pass

    try:
        raise_first()
    except SecondError:  # expected-warning {{unreachable 'except' clause}}
        pass
    except:
        pass

    try:
        raise_first()
    except:
        pass
    except FirstError:  # expected-warning {{unreachable 'except' clause}}
        pass


def unhandled_typed_error():
    # expected-error @+1 {{unhandled error types in try body: 'SecondError', 'Error'}}
    try:
        raise_first()
        raise_second()
        raise Error()
    except FirstError:
        pass
