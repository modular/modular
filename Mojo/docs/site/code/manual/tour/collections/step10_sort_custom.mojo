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


def shorter(a: String, b: String) -> Bool:
    return a.byte_length() < b.byte_length()


def main():
    var names: List = ["Grace", "Barbara", "Zoe"]
    sort(names, shorter)
    print(names)


# CHECK: [Zoe, Grace, Barbara]
