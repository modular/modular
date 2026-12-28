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
    var line = "  one, two, three\n"
    var words = List(line.strip().split(","))
    print(len(words))
    for word in words:
        print(t"[{word}] [{word.strip()}]")
    print(";".join(words))


# CHECK: 3
# CHECK-NEXT: [one] [one]
# CHECK-NEXT: [ two] [two]
# CHECK-NEXT: [ three] [three]
# CHECK-NEXT: one; two; three
