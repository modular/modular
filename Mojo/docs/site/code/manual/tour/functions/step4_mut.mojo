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


def step_down(mut number: Int) -> Bool:
    if number == 0:
        return False
    number -= 1
    return True


def main():
    var n = 3
    while step_down(n):
        print(n)


# CHECK: 2
# CHECK-NEXT: 1
# CHECK-NEXT: 0
