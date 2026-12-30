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
    var numbers = [1, 2, 3]
    var num_copy = numbers[1]  # var creates a copy of the value
    ref num_ref = numbers[1]  # ref creates a reference to the value
    num_ref = 4
    print(num_copy)
    print(numbers[1])


# CHECK: 2
# CHECK-NEXT: 4
