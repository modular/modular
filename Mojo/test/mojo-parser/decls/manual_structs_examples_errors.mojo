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

# RUN: %parse-mojo-isolated -split-input-file -verify-diagnostics %s


# expected-error @below {{has an explicitly declared fieldwise initializer}}
@fieldwise_init
struct DuplicateInitializer:
    var x: Int
    var y: Int

    # expected-note @below {{initializer declared here}}
    def __init__(out self, x: Int, y: Int):
        self.x = x
        self.y = y


# -----


@fieldwise_init
struct ReadOnlyMethod:
    var x: Int
    var y: Int

    def move_x(self, distance: Int):
        # expected-error @below {{expression must be mutable for in-place operator destination}}
        self.x += distance


# -----


@fieldwise_init
struct Point[T: Copyable & Deinitable]:
    var x: Self.T
    var y: Self.T


def main():
    var point = Point(1, 2)
    # expected-error @below {{cannot implicitly convert 'Point[FloatDyn]' value to 'Point[Int]': no implicit constructor found}}
    point = Point(1.5, 2.5)
