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

# RUN: not %mojo %s 2>&1 | FileCheck %s

# The enclosing function raises ValidationError, but an error that no except
# clause handles doesn't propagate on its own.
# CHECK: error: unhandled error types in try body: 'ValidationError'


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


@fieldwise_init
struct CodeError(Copyable, Writable):
    var code: Int


def raise_code() raises CodeError:
    raise CodeError(3)


def check(username: String) raises ValidationError:
    try:
        raise_code()
        _ = validate_username(username)
    except CodeError as e:
        print("code", e.code)


def main():
    try:
        check("")
    except as e:
        print(e)
