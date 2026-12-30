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

# CHECK: error: cannot call function that may raise in a context that cannot raise
# CHECK: note: try surrounding the call in a 'try' block
# CHECK: note: or mark surrounding function as 'raises'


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


# start-non-raising-caller
# This doesn't compile: validate_username() can raise
def process_name(name: String):
    print(validate_username(name))


# This compiles: the error is handled
def process_name_safe(name: String):
    try:
        print(validate_username(name))
    except as e:
        print("Invalid:", e)
    # end-non-raising-caller


def main():
    process_name("alice")
    process_name_safe("")
