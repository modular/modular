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


@fieldwise_init
struct Point[T: Copyable & Deinitable]:
    var x: Self.T
    var y: Self.T


def main():
    var ints = Point(1, 2)
    var floats = Point(1.5, 2.5)
    print(ints.x, ints.y)
    print(floats.x, floats.y)


# CHECK: 1 2
# CHECK-NEXT: 1.5 2.5
