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


def scale(n: Int, factor: Int = 2) -> Int:
    return n * factor


def main():
    print(scale(5))
    print(scale(5, factor=3))
    print(scale(factor=4, n=5))


# CHECK: 10
# CHECK-NEXT: 15
# CHECK-NEXT: 20
