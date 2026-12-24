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


@fieldwise_init
struct ValidationError(Copyable, Writable):
    var field: String
    var reason: String

    def write_to(self, mut writer: Some[Writer]):
        writer.write("ValidationError(", self.field, "): ", self.reason)


# start-wrap-error
def validate_with_error(value: Int) raises -> Int:
    if value < 0:
        raise "value cannot be negative"
    return value


def wrapped_validate(value: Int) raises ValidationError -> Int:
    try:
        return validate_with_error(value)
    except as e:
        raise ValidationError(field="value", reason=String(e))
        # end-wrap-error


# start-bare-raises
def validate_typed(value: Int) raises ValidationError -> Int:
    if value < 0:
        raise ValidationError(field="value", reason="cannot be negative")
    return value


# Anti-pattern: bare raises erases type info at compile time
def validate_bare_raises(value: Int) raises -> Int:
    return validate_typed(value)
    # end-bare-raises


# start-error-caller
def error_caller():
    try:
        _ = validate_typed(-5)
    except as e:
        # e is a ValidationError: field access works
        print("Field:", e.field, "Reason:", e.reason)
        # end-error-caller


# start-mixed-error-types
def error_func() raises -> Int:
    raise "something went wrong"


def typed_func() raises ValidationError -> Int:
    raise ValidationError(field="x", reason="invalid")


def mixed():
    try:
        _ = typed_func()  # raises ValidationError
        _ = error_func()  # raises Error
    except as e:
        # e is typed as Error: no field access available
        print(e)
        # end-mixed-error-types


# start-mixed-typed-clause
def mixed_typed():
    try:
        _ = typed_func()
        _ = error_func()
    except ValidationError as e:
        print("Field:", e.field, "Reason:", e.reason)
    except as e:
        print(e)
        # end-mixed-typed-clause


def main():
    print("--- Wrapping Error into typed errors ---")
    try:
        _ = wrapped_validate(-5)
    except as e:
        print("Field:", e.field, "Reason:", e.reason)

    print("--- Catching typed errors ---")
    error_caller()

    print("--- Bare raises (type erased) ---")
    # start-bare-raises-caller
    try:
        _ = validate_bare_raises(-5)
    except as e:
        # e is typed as Error: no field access available
        # e.field would not compile here
        print(e)
    # end-bare-raises-caller

    print("--- Mixed error types ---")
    mixed()
    mixed_typed()
