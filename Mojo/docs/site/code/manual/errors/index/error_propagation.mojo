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


@fieldwise_init
struct ValidationError(Copyable, Writable):
    var field: String
    var reason: String

    def write_to(self, mut writer: Some[Writer]):
        writer.write("ValidationError(", self.field, "): ", self.reason)


def validate_username(username: String) raises ValidationError -> String:
    if username.byte_length() == 0:
        raise ValidationError(field="username", reason="cannot be empty")
    return username


def read_file_fn(path: String) raises -> String:
    if not path:
        raise "path cannot be empty"
    return "contents of " + path


@fieldwise_init
struct CodeError(Copyable, Writable):
    var code: Int


def raise_code() raises CodeError:
    raise CodeError(3)


# start-reraise-unhandled
def check_inputs(username: String, path: String) raises:
    try:
        _ = validate_username(username)
        _ = read_file_fn(path)
    except ValidationError as e:
        print("Invalid", e.field + ":", e.reason)
    except:
        raise
        # end-reraise-unhandled


def reraise_binding(path: String) raises:
    try:
        _ = validate_username("alice")
        _ = read_file_fn(path)
    except ValidationError as e:
        print("Invalid", e.field + ":", e.reason)
    except as e:
        raise e^


def finally_only() raises ValidationError:
    try:
        _ = validate_username("")
    finally:
        print("finally ran")


# start-named-error-in-bare-raises
def bare_raises() raises:
    raise ValidationError(field="email", reason="missing")
    # end-named-error-in-bare-raises


def reraise_typed_into_bare() raises:
    try:
        raise_code()
    except CodeError as e:
        print("Handling code", e.code)
        raise e


def main():
    # CHECK: Caller got: std.builtin.error.Error path cannot be empty
    try:
        check_inputs("alice", "")
    except as e:
        print("Caller got:", reflect[type_of(e)].name(), e)

    # CHECK: Caller got: std.builtin.error.Error path cannot be empty
    try:
        reraise_binding("")
    except as e:
        print("Caller got:", reflect[type_of(e)].name(), e)

    # A try block with no except clause propagates its errors unchanged.
    # CHECK: finally ran
    # CHECK-NEXT: Caller got: {{.*}}ValidationError ValidationError(username): cannot be empty
    try:
        finally_only()
    except as e:
        print("Caller got:", reflect[type_of(e)].name(), e)

    # A Writable error raised from a bare `raises` function becomes an Error
    # that keeps the original message.
    # CHECK: Caller got: std.builtin.error.Error ValidationError(email): missing
    try:
        bare_raises()
    except as e:
        print("Caller got:", reflect[type_of(e)].name(), e)

    # CHECK: Handling code 3
    # CHECK-NEXT: Caller got: std.builtin.error.Error CodeError(code=3)
    try:
        reraise_typed_into_bare()
    except as e:
        print("Caller got:", reflect[type_of(e)].name(), e)
