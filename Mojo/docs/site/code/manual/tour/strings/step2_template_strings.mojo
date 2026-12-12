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
    var item = "Apples"
    var cost = 1
    print(t"{item} cost ${cost} each, or ${cost * 2} for three")

    var line = String(t"{item},{cost}")
    print(line == "Apples,1")


# CHECK: Apples cost $1 each, or $2 for three
# CHECK-NEXT: True
