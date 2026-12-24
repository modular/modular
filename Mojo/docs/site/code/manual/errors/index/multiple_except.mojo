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


def validate_username(username: String) raises ValidationError -> String:
    if username.byte_length() == 0:
        raise ValidationError(field="username", reason="cannot be empty")
    return username


def read_file_fn(path: String) raises -> String:
    if not path:
        raise "path cannot be empty"
    return "contents of " + path


# import placed below so it shows up in the code snippet
# start-typed-except-clauses
from std.io import IOError


def load_profile(username: String, path: String):
    try:
        var name = validate_username(username)
        var file = open(path, "r")
        print("Loading profile for", name)
        file^.close()
    except ValidationError as e:
        print("Invalid", e.field + ":", e.reason)
    except IOError as e:
        print("Can't open profile:", e)
        # end-typed-except-clauses


# start-untyped-fallback
def check_inputs(username: String, path: String):
    try:
        _ = validate_username(username)
        _ = read_file_fn(path)
    except ValidationError as e:
        print("Invalid", e.field + ":", e.reason)
    except as e:
        print("Other error:", e)
        # end-untyped-fallback


def main():
    # CHECK: Invalid username: cannot be empty
    load_profile("", "profile.txt")
    # CHECK: Can't open profile: open /no/such/file: No such file or directory
    load_profile("alice", "/no/such/file")
    # CHECK: Other error: path cannot be empty
    check_inputs("alice", "")
