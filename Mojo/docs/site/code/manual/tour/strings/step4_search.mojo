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
    var text = "hello, world"
    if case .some(comma_offset) = text.find(","):
        print(comma_offset)
        print(text[byte=0:comma_offset])
        print(text[byte = comma_offset + 1 :])
    print("hello" in text)
    print(text.startswith("hi"))


# CHECK: 5
# CHECK-NEXT: hello
# CHECK-NEXT:  world
# CHECK-NEXT: True
# CHECK-NEXT: False
