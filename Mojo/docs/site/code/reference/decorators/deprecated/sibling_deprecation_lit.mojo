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
# Tests for reference/decorators/deprecated.mdx: a comptime member's `use`
# names a sibling member. A use reports the replacement. The lit harness
# builds with -Werror, which turns the warning into an error, so the second
# build ignores the deprecation to show that the program still runs.
#
# RUN: not %mojo-build %s -o %t.fail 2>&1 | FileCheck %s --check-prefix=WARN
# RUN: %mojo-build --ignore-deprecated=Buffer.size %s -o %t
# RUN: %t | FileCheck %s

# WARN: 'size' is deprecated, use 'capacity' instead
# CHECK: 128


struct Buffer:
    comptime capacity = 128

    @deprecated(use=capacity)
    comptime size = 128


def main():
    print(Buffer.size)
