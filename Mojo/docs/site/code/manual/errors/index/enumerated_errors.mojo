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


# start-enumerated-error
enum FileError(Equatable, ImplicitlyCopyable, Writable):
    case not_found
    case permission_denied
    case already_exists
    # end-enumerated-error


# start-enumerated-open-file
def open_file(path: String) raises FileError -> String:
    if not path:
        raise .not_found
    if path == "/secret":
        raise .permission_denied
    if path == "/existing":
        raise .already_exists
    return "Contents of " + path
    # end-enumerated-open-file


def main():
    try:
        print(open_file("/data"))
    except as e:
        print("Unexpected error:", e)

    # start-enumerated-handler
    try:
        print(open_file("/secret"))
    except as e:
        match e:
            case .not_found:
                print("Not found:", e)
            case .permission_denied:
                print("Permission denied:", e)
            case .already_exists:
                print("Already exists:", e)
    # end-enumerated-handler
