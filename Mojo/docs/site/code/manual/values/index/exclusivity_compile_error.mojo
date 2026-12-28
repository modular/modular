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

# RUN: not %mojo %s 2>&1 | FileCheck %s


# `shift_right()` is defined once in references.mojo, for the examples that
# compile. This file can't import it, because it has to fail to build.
def shift_right(mut dst: List[Int], src: List[Int]):
    for i in range(len(src) - 1):
        dst[i + 1] = src[i]


# The manual quotes this diagnostic in an `output` block; keep the two in sync.
# CHECK: error: aliasing values passed mutably to 'dst' argument and passed immutably to 'src' argument in 'shift_right' call
# start-in-place
def in_place():
    var values: List = [1, 2, 3, 4]
    shift_right(values, values)
    # end-in-place


def main():
    pass
