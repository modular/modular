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


def half(field: StringSpan) raises -> Float64:
    return Float64(field) / 2


def main() raises:
    var line = "  3.5, 8\n"
    var fields = List(line.strip().split(","))
    var x = Float64(fields[0])
    var y = half(fields[1])
    print(x)
    print(y)


# CHECK: 3.5
# CHECK-NEXT: 4.0
