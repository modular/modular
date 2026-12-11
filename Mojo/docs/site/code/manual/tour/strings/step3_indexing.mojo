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
    var word = "hello"
    print("bytes:", word.byte_length())
    print("codepoints:", word.count_codepoints())
    print(word[byte=0:2])

    var label = "10°C"
    print("bytes:", label.byte_length())
    print("codepoints:", label.count_codepoints())
    print(label[codepoint=3])  # Using byte=3 would crash the program


# CHECK: bytes: 5
# CHECK-NEXT: codepoints: 5
# CHECK-NEXT: he
# CHECK-NEXT: bytes: 5
# CHECK-NEXT: codepoints: 4
# CHECK-NEXT: C
