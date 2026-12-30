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


def main():
    var values = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
    # A comprehension that doubles each value if it's an even number
    var even_doubles = [
        value + value  # Double the value
        for value in values  # All values
        if value % 2 == 0
    ]  # Only evens
    print(even_doubles)


# CHECK: [4, 8, 16, 20, 24]
