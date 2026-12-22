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
"""Defines the builtin `Never` type.

These are Mojo built-ins, so you don't need to import them.
"""


union Never(TrivialRegisterPassable):
    """The type of a value that can't exist.

    A function that returns `Never` doesn't return, and a function that
    `raises Never` doesn't raise, so its callers don't need a `try`.

    Example:

    ```mojo
    def double(x: Int) raises Never -> Int:
        return x * 2


    def main():
        print(double(21))  # `double()` can't raise.
    ```
    """
