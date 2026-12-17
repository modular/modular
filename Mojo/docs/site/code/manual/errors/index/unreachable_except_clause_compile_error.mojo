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

# CHECK: {{warning|error}}: unreachable 'except' clause


@fieldwise_init
struct ValidationError(Copyable, Writable):
    var field: String
    var reason: String


def validate_username(username: String) raises ValidationError -> String:
    if username.byte_length() == 0:
        raise ValidationError(field="username", reason="cannot be empty")
    return username


def read_file_fn(path: String) raises -> String:
    if not path:
        raise "path cannot be empty"
    return "contents of " + path


# start-unreachable-except
def check_inputs(username: String, path: String):
    try:
        _ = validate_username(username)
        _ = read_file_fn(path)
    except Error as e:
        print("Read file error.")
    except ValidationError as e:
        print("Invalid", e.field + ":", e.reason)
        # end-unreachable-except


def main():
    check_inputs("alice", "")
