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


def is_empty[T: Sized](value: T) -> Bool:
    return len(value) == 0


def main():
    var empty: List[Int] = []
    var nums = [1, 2, 3]
    print(is_empty(empty))
    print(is_empty(nums))


# CHECK: True
# CHECK-NEXT: False
