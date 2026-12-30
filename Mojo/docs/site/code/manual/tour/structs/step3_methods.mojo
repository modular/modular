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

from std.math import abs


@fieldwise_init
struct Point:
    var x: Int
    var y: Int

    def distance_to(self, other: Self) -> Int:
        return abs(other.x - self.x) + abs(other.y - self.y)

    def move(mut self, dx: Int, dy: Int):
        self.x += dx
        self.y += dy


def main():
    var point = Point(1, 2)
    print(point.distance_to(Point(4, 6)))
    point.move(2, 3)
    print(point.x, point.y)


# CHECK: 7
# CHECK-NEXT: 3 5
