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


# the following two -raise-forms snippets should be concatenated in
# the MDX file.
def raise_explicit_form() raises:
    # start-raise-forms
    raise Error("file not found")
    # end-raise-forms


def raise_implicit_form() raises:
    # start-raise-forms
    raise "file not found"
    # end-raise-forms


# start-read-file-fn
def read_file_fn(path: String) raises -> String:
    if not path:
        raise "path cannot be empty"
    return "contents of " + path
    # end-read-file-fn


def main():
    try:
        print(read_file_fn("data.txt"))
        print(read_file_fn(""))
    except as e:
        print("Error:", e)
