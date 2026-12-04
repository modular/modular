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
"""Implements the error types that string operations raise."""


struct UTF8Error(Equatable, TrivialRegisterPassable, Writable):
    """Signals that a byte sequence is not valid UTF-8.

    Examples:

    ```mojo
    from std.collections.string import UTF8Error

    var bytes = [Byte(ord("m")), Byte(ord("o")), 0xFF, Byte(ord("j"))]
    try:
        _ = String(from_utf8=bytes)
    except e:
        print(e.valid_up_to())  # 2
        print(e)  # invalid UTF-8 at byte index 2
    ```
    """

    var _valid_up_to: Int

    @doc_hidden
    def __init__(out self, *, valid_up_to: Int):
        """Constructs an error for bytes whose valid UTF-8 prefix ends at
        `valid_up_to`.

        Args:
            valid_up_to: The length, in bytes, of the longest valid UTF-8
                prefix.
        """
        self._valid_up_to = valid_up_to

    def valid_up_to(self) -> Int:
        """Returns the length, in bytes, of the longest valid UTF-8 prefix.

        The bytes before this index decode without error, so a caller can
        keep that prefix and handle the rest separately.

        Returns:
            The byte index where the invalid UTF-8 starts.
        """
        return self._valid_up_to

    def write_to(self, mut writer: Some[Writer]):
        """Writes a description of the error.

        Args:
            writer: The writer to write to.
        """
        writer.write("invalid UTF-8 at byte index ", self._valid_up_to)
