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

from std.os.path import join
from std.tempfile import TemporaryDirectory
from std.testing import assert_equal


# empty method to suppress "unused variable" warnings
# in the middle of snippets
def process_content(content: String):
    _ = content


def read_without_cleanup(input_file: String) raises:
    # start-naive-read
    # Obtain a file handle to read from storage
    var f = open(input_file, "r")
    var content = f.read()
    # Process the content as needed
    process_content(content)
    # Close the file handle
    f^.close()
    # end-naive-read


def read_with_finally(input_file: String) raises:
    # start-finally-read
    # Obtain a file handle to read from storage
    var f = open(input_file, "r")

    try:
        var content = f.read()
        # Process the content as needed
        process_content(content)
    finally:
        # Ensure that the file handle is closed even if read() raises an error
        f^.close()
    # end-finally-read


def read_with_context_mgr(input_file: String) raises:
    # start-with-read
    with open(input_file, "r") as f:
        var content = f.read()
        # Process the content as needed
        process_content(content)
    # end-with-read


def uppercase_copy(input_file: String, output_file: String) raises:
    # start-with-multiple
    with open(input_file, "r") as f_in, open(output_file, "w") as f_out:
        var input_text = f_in.read()
        var output_text = input_text.upper()
        f_out.write(output_text)
    # end-with-multiple


def main() raises:
    with TemporaryDirectory() as tmp:
        var input_file = join(tmp, "input.txt")
        var output_file = join(tmp, "output.txt")
        with open(input_file, "w") as f:
            f.write("hello, world")

        read_without_cleanup(input_file)
        read_with_finally(input_file)
        read_with_context_mgr(input_file)
        uppercase_copy(input_file, output_file)

        with open(output_file, "r") as f:
            assert_equal(f.read(), "HELLO, WORLD")
