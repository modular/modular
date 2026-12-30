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


# start-union-error
@fieldwise_init
struct NotFoundError(Copyable, Writable):
    var path: String

    def write_to(self, mut writer: Some[Writer]):
        writer.write("file not found: ", self.path)


@fieldwise_init
struct PermissionError(Copyable, Writable):
    var path: String
    var required_role: String

    def write_to(self, mut writer: Some[Writer]):
        writer.write(
            "permission denied on ",
            self.path,
            " (requires ",
            self.required_role,
            ")",
        )


union FileError(Copyable, Writable):
    case not_found(NotFoundError)
    case permission_denied(PermissionError)
    # end-union-error


# start-union-open-file
def open_file(path: String) raises FileError -> String:
    if not path:
        raise .not_found(NotFoundError(""))
    if path == "/secret":
        raise .permission_denied(PermissionError("/secret", "admin"))
    return "Contents of " + path
    # end-union-open-file


def main():
    try:
        print(open_file("/data"))
    except as e:
        print("Unexpected error:", e)

    # start-union-handler
    try:
        print(open_file("/secret"))
    except as e:
        match e:
            case .not_found(err):
                print("Not found:", err)
            case .permission_denied(err):
                print("Access denied:", err)
    # end-union-handler

    try:
        print(open_file(""))
    except as e:
        print("Caught:", e)
